import os
import argparse

TABPFN_API_KEY = os.getenv("TABPFN_API_KEY")

if TABPFN_API_KEY:
    os.environ["TABPFN_API_KEY"] = TABPFN_API_KEY
    os.environ["PRIOR_API_KEY"] = TABPFN_API_KEY

import numpy as np
import pandas as pd
import torch
torch.set_num_threads(6)
torch.set_num_interop_threads(2)
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from embedding.pipelines.circuitnet import load_packages

import tabpfn
if TABPFN_API_KEY and hasattr(tabpfn, "login"):
    try:
        tabpfn.login(api_key=TABPFN_API_KEY)
    except Exception:
        pass
from tabpfn import TabPFNRegressor

TARGETS = ["power_total", "max_at", "tns"]
PLOT_TARGET_MAP = {"power_total": "power", "max_at": "max_at", "tns": "tns"}
PCA_DIM = 32
N_SPLITS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def transform_target(y, target_name):
    """Перевод таргетов в лог-пространство для обучения."""
    if target_name in ["power_total", "max_at"]:
        return np.log(np.maximum(y, 1e-6))
    elif target_name == "tns":
        return -np.log1p(np.abs(y))
    return y


def inverse_transform_target(y_trans, target_name):
    """Обратный перевод из лог-пространства в исходные единицы."""
    if target_name in ["power_total", "max_at"]:
        return np.exp(y_trans)
    elif target_name == "tns":
        y_clipped = np.minimum(y_trans, 0.0)
        return -(np.expm1(np.abs(y_clipped)))
    return y_trans


def compute_standard_metrics(y_true, y_pred, target_name, prefix=""):
    """Вычисление базовых регрессионных метрик."""
    if np.std(y_pred) < 1e-9 or np.std(y_true) < 1e-9:
        pcc = 0.0
    else:
        pcc, _ = pearsonr(y_true, y_pred)

    if prefix == "Log_":
        mape = np.nan
    elif target_name == "tns":
        mask = np.abs(y_true) > 1e-3
        mape = (
            np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0
            if mask.sum() > 0
            else np.nan
        )
    else:
        mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100.0

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    res = {
        f"{prefix}PCC": pcc,
        f"{prefix}MAE": mae,
        f"{prefix}RMSE": rmse,
        f"{prefix}R2": r2,
    }
    if prefix != "Log_":
        res[f"{prefix}MAPE_%"] = mape
    return res


def compute_dse_ranking_metrics(y_true_raw, y_pred_raw, target_name):
    """Метрики ранжирования для DSE."""
    higher_is_better = (target_name == "tns")

    if np.std(y_pred_raw) < 1e-9 or np.std(y_true_raw) < 1e-9:
        rho = 0.0
    else:
        rho, _ = spearmanr(y_true_raw, y_pred_raw)

    if higher_is_better:
        pred_sorted_idx = np.argsort(-y_pred_raw)
        true_optimum = np.max(y_true_raw)
    else:
        pred_sorted_idx = np.argsort(y_pred_raw)
        true_optimum = np.min(y_true_raw)

    regrets = {}
    for k in [1, 5]:
        top_k_idx = pred_sorted_idx[:k]
        top_k_true_vals = y_true_raw[top_k_idx]
        if higher_is_better:
            best_found = np.max(top_k_true_vals)
            regrets[f"Regret@{k}"] = max(0.0, true_optimum - best_found)
        else:
            best_found = np.min(top_k_true_vals)
            regrets[f"Regret@{k}"] = max(0.0, best_found - true_optimum)

    top_fraction = 0.10
    n_top = max(1, int(len(y_true_raw) * top_fraction))

    if higher_is_better:
        true_top_set = set(np.argsort(-y_true_raw)[:n_top])
    else:
        true_top_set = set(np.argsort(y_true_raw)[:n_top])

    pred_top_set = set(pred_sorted_idx[:n_top])
    recall_10 = (len(true_top_set & pred_top_set) / n_top) * 100.0

    return {
        "Spearman": rho,
        "Regret@1": regrets["Regret@1"],
        "Regret@5": regrets["Regret@5"],
        "Recall@10%": recall_10,
    }


def get_model():
    try:
        return TabPFNRegressor(device='cuda')
    except Exception:
        return TabPFNRegressor(device='cuda', n_estimators=4)


def evaluate_setup(X_emb, X_yosys, y_raw, groups, is_clean, target_name, use_emb=True, use_yosys=True):
    y_trans = transform_target(y_raw, target_name)
    gkf = GroupKFold(n_splits=N_SPLITS)

    oof_preds_trans = np.zeros(len(y_trans))
    oof_q10_trans = np.zeros(len(y_trans))
    oof_q90_trans = np.zeros(len(y_trans))

    clean_idx = np.where(is_clean)[0]
    leaked_idx = np.where(~is_clean)[0]

    for fold, (c_train_rel_idx, c_test_rel_idx) in enumerate(gkf.split(clean_idx, groups=groups[clean_idx])):
        train_clean_idx = clean_idx[c_train_rel_idx]
        val_idx = clean_idx[c_test_rel_idx]

        train_idx = np.concatenate([train_clean_idx, leaked_idx])

        parts_train = []
        parts_val = []

        if use_emb:
            scaler = StandardScaler()
            X_emb_tr_scaled = scaler.fit_transform(X_emb[train_idx])
            X_emb_va_scaled = scaler.transform(X_emb[val_idx])

            pca = PCA(n_components=PCA_DIM, random_state=42)
            parts_train.append(pca.fit_transform(X_emb_tr_scaled))
            parts_val.append(pca.transform(X_emb_va_scaled))

        if use_yosys:
            scaler_y = StandardScaler()
            parts_train.append(scaler_y.fit_transform(X_yosys[train_idx]))
            parts_val.append(scaler_y.transform(X_yosys[val_idx]))

        X_train_final = np.hstack(parts_train)
        X_val_final = np.hstack(parts_val)

        y_train = y_trans[train_idx]
        model = get_model()

        if hasattr(model, "max_features") and len(X_train_final) > 1000:
            np.random.seed(42 + fold)
            sub_idx = np.random.choice(len(X_train_final), size=1000, replace=False)
            model.fit(X_train_final[sub_idx], y_train[sub_idx])
        else:
            model.fit(X_train_final, y_train)

        q_preds = model.predict(X_val_final, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
        if isinstance(q_preds, list):
            oof_q10_trans[val_idx] = q_preds[0]
            oof_preds_trans[val_idx] = q_preds[1]
            oof_q90_trans[val_idx] = q_preds[2]
        else:
            oof_q10_trans[val_idx] = q_preds[:, 0]
            oof_preds_trans[val_idx] = q_preds[:, 1]
            oof_q90_trans[val_idx] = q_preds[:, 2]

    oof_preds_orig_clean = inverse_transform_target(oof_preds_trans[clean_idx], target_name)
    oof_q10_orig_clean = inverse_transform_target(oof_q10_trans[clean_idx], target_name)
    oof_q90_orig_clean = inverse_transform_target(oof_q90_trans[clean_idx], target_name)

    metrics_log = compute_standard_metrics(
        y_trans[clean_idx],
        oof_preds_trans[clean_idx],
        target_name,
        prefix="Log_"
    )

    metrics_raw = compute_standard_metrics(
        y_raw[clean_idx],
        oof_preds_orig_clean,
        target_name,
        prefix="Raw_"
    )

    metrics_dse = compute_dse_ranking_metrics(
        y_raw[clean_idx],
        oof_preds_orig_clean,
        target_name
    )

    return {
        "metrics": {
            "PCC (log)": metrics_log["Log_PCC"],
            "MAE (log)": metrics_log["Log_MAE"],
            "R2 (log)": metrics_log["Log_R2"],
            "MAPE (raw, %)": metrics_raw["Raw_MAPE_%"],
            "Spearman": metrics_dse["Spearman"],
            "Regret@1": metrics_dse["Regret@1"],
            "Regret@5": metrics_dse["Regret@5"],
            "Recall@10%": metrics_dse["Recall@10%"],
        },
        "predictions": {
            "indices": clean_idx,
            "y_true": y_raw[clean_idx],
            "y_pred": oof_preds_orig_clean,
            "q10": oof_q10_orig_clean,
            "q90": oof_q90_orig_clean
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate TabPFN on RTL embeddings")
    parser.add_argument("--emb_dir", type=str, required=True, help="Path to the embeddings directory")
    parser.add_argument("--yosys_csv", type=str, default="data/yosys_features_2004.csv", help="Path to Yosys features CSV")
    parser.add_argument("--dedup_csv", type=str, default="embeddings/leakage/circuitNetv3__default/dedup.csv", help="Path to dedup.csv")
    parser.add_argument("--clean_txt", type=str, default="embeddings/leakage/circuitNetv3__default/clean_dedup.txt", help="Path to clean_dedup.txt")
    parser.add_argument("--out_csv", type=str, default="plot_data.csv", help="Path to save plotting data")
    args = parser.parse_args()

    print(f"[1/3] Загрузка данных (Device: {DEVICE}, TabPFN strictly enforced)...")
    print(f"[>] Источник эмбеддингов: {args.emb_dir}")
    X_emb_raw, y_all, ids, label_names = load_packages(args.emb_dir)

    df_yosys = pd.read_csv(args.yosys_csv)
    df_yosys = df_yosys.set_index("design_id").reindex(ids).reset_index()

    try:
        df_groups = pd.read_csv(args.dedup_csv)
        if "id" in df_groups.columns:
            df_groups = df_groups.rename(columns={"id": "design_id"})
        df_yosys = pd.merge(df_yosys, df_groups, on="design_id", how="left")

        group_cols = [c for c in df_yosys.columns if "group" in c.lower()]
        if len(group_cols) > 0:
            group_col_name = group_cols[0]
            groups_all = df_yosys[group_col_name].fillna(df_yosys["top_module"]).values
        else:
            groups_all = df_yosys["top_module"].fillna("unknown").values
    except FileNotFoundError:
        print(f"[!] {args.dedup_csv} не найден, используем классический top_module")
        groups_all = df_yosys["top_module"].fillna("unknown").values

    try:
        with open(args.clean_txt, "r") as f:
            clean_ids = set(line.strip() for line in f if line.strip())
        is_clean_all = df_yosys["design_id"].astype(str).isin(clean_ids).values
    except FileNotFoundError:
        print(f"[!] {args.clean_txt} не найден! Выборка не будет отфильтрована.")
        is_clean_all = np.ones(len(df_yosys), dtype=bool)

    mask = (df_yosys["status"] == "ok").values

    X_emb = X_emb_raw[mask]
    y_all = y_all[mask]
    df_yosys = df_yosys[mask]
    groups = groups_all[mask]
    is_clean = is_clean_all[mask]
    valid_ids = df_yosys["design_id"].values

    print(f"[+] Всего валидных дизайнов после дедупликации: {mask.sum()}")
    print(f"[+] Из них ЧИСТЫХ (для Test/Val и Train): {is_clean.sum()}")
    print(f"[+] Из них пересекающихся с DeepRTL (ТОЛЬКО для Train): {(~is_clean).sum()}")

    yosys_cols = [
        "clock_constraint",
        "num_wires",
        "num_wire_bits",
        "num_cells",
        "num_dff",
        "num_comb_cells",
        "abc_logic_depth",
    ]
    X_yosys = df_yosys[yosys_cols].values

    setups = [
        ("LLM Only (PCA-32)", True, False),
        ("Yosys Only", False, True),
        ("LLM (PCA-32) + Yosys", True, True),
    ]

    all_results = []
    plot_data_rows = []

    print(f"\n[2/3] Запуск экспериментов (OOF строго на {is_clean.sum()} чистых дизайнах)...")
    for target in TARGETS:
        t_idx = list(label_names).index(target)
        y_raw = y_all[:, t_idx]
        print(f"\n==================== {target.upper()} ====================")

        for setup_name, use_emb, use_yosys in setups:
            res = evaluate_setup(
                X_emb,
                X_yosys,
                y_raw,
                groups,
                is_clean,
                target_name=target,
                use_emb=use_emb,
                use_yosys=use_yosys,
            )
            metrics = res["metrics"]
            preds = res["predictions"]

            all_results.append({"Target": target, "Setup": setup_name, **metrics})
            print(
                f"  [{setup_name:20s}] "
                f"PCC(log): {metrics['PCC (log)']:.4f} | "
                f"MAE(log): {metrics['MAE (log)']:.4f} | "
                f"R2(log): {metrics['R2 (log)']:.4f} | "
                f"MAPE(raw): {metrics['MAPE (raw, %)']:.2f}% | "
                f"Spearman: {metrics['Spearman']:.4f} | "
                f"Regret@1: {metrics['Regret@1']:.4f} | "
                f"Recall@10%: {metrics['Recall@10%']:.1f}%"
            )

            if setup_name in ["Yosys Only", "LLM (PCA-32) + Yosys"]:
                model_label = "hybrid" if "LLM" in setup_name else "yosys"
                plot_target = PLOT_TARGET_MAP[target]
                clean_design_ids = valid_ids[preds["indices"]]

                for d_id, yt, yp, q10, q90 in zip(
                    clean_design_ids, preds["y_true"], preds["y_pred"], preds["q10"], preds["q90"]
                ):
                    plot_data_rows.append({
                        "design": d_id,
                        "target": plot_target,
                        "model": model_label,
                        "y_true": yt,
                        "y_pred": yp,
                        "q10": q10,
                        "q90": q90
                    })

    print("\n" + "=" * 115)
    print("ИТОГОВЫЙ СВОДНЫЙ ОТЧЕТ (LOG-МЕТРИКИ + RAW MAPE + DSE РАНЖИРОВАНИЕ)")
    print("=" * 115)
    res_df = pd.DataFrame(all_results)

    for target in TARGETS:
        print(f"\n==================== {target.upper()} ====================")
        sub = res_df[res_df["Target"] == target].copy()

        cols = [
            "Setup",
            "PCC (log)",
            "MAE (log)",
            "R2 (log)",
            "MAPE (raw, %)",
            "Spearman",
            "Regret@1",
            "Regret@5",
            "Recall@10%"
        ]
        fmts = {
            "PCC (log)": "{:.4f}".format,
            "MAE (log)": "{:.4f}".format,
            "R2 (log)": "{:.4f}".format,
            "MAPE (raw, %)": "{:.2f}%".format,
            "Spearman": "{:.4f}".format,
            "Regret@1": "{:.4f}".format,
            "Regret@5": "{:.4f}".format,
            "Recall@10%": "{:.1f}%".format,
        }
        print(sub[cols].to_string(index=False, formatters=fmts))
    print("=" * 115)

    plot_df = pd.DataFrame(plot_data_rows)
    plot_df.to_csv(args.out_csv, index=False)
    print(f"\n[+] Данные для отрисовки сохранены в {args.out_csv}")


if __name__ == "__main__":
    main()