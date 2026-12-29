import os
import argparse
from pathlib import Path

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

try:
    import tabpfn
    if TABPFN_API_KEY and hasattr(tabpfn, "login"):
        try:
            tabpfn.login(api_key=TABPFN_API_KEY)
        except Exception:
            pass
    from tabpfn import TabPFNRegressor
    TABPFN_AVAILABLE = True
except ImportError:
    TABPFN_AVAILABLE = False
    from lightgbm import LGBMRegressor

TARGETS = ["power_total", "max_at", "tns"]
PCA_DIM = 32
N_SPLITS = 5
DEVICE = "cpu"


def transform_target(y, target_name):
    if target_name in ["power_total", "max_at"]:
        return np.log(np.maximum(y, 1e-6))
    elif target_name == "tns":
        return -np.log1p(np.abs(y))
    return y


def inverse_transform_target(y_trans, target_name):
    if target_name in ["power_total", "max_at"]:
        return np.exp(y_trans)
    elif target_name == "tns":
        y_clipped = np.minimum(y_trans, 0.0)
        return -(np.expm1(np.abs(y_clipped)))
    return y_trans


def compute_metrics(y_true_trans, y_pred_trans, y_true_raw, y_pred_raw, target_name):
    # Метрики в log-пространстве
    if np.std(y_pred_trans) < 1e-9 or np.std(y_true_trans) < 1e-9:
        pcc_log = 0.0
        spearman_corr = 0.0
    else:
        pcc_log, _ = pearsonr(y_true_trans, y_pred_trans)
        spearman_corr, _ = spearmanr(y_true_trans, y_pred_trans)

    mae_log = mean_absolute_error(y_true_trans, y_pred_trans)
    r2_log = r2_score(y_true_trans, y_pred_trans)

    # Метрики в raw-пространстве (физические единицы)
    if target_name == "tns":
        mask = np.abs(y_true_raw) > 1e-3
        mape_raw = (
            np.mean(np.abs((y_true_raw[mask] - y_pred_raw[mask]) / y_true_raw[mask])) * 100.0
            if mask.sum() > 0
            else np.nan
        )
    else:
        mape_raw = np.mean(np.abs((y_true_raw - y_pred_raw) / np.maximum(np.abs(y_true_raw), 1e-6))) * 100.0

    return {
        "PCC (log)": pcc_log,
        "MAE (log)": mae_log,
        "R2 (log)": r2_log,
        "MAPE (raw, %)": mape_raw,
        "Spearman": spearman_corr,
    }


def get_model():
    if TABPFN_AVAILABLE:
        try:
            return TabPFNRegressor(device='cuda')
        except Exception:
            return TabPFNRegressor(device='cuda', n_estimators=4)
    else:
        return LGBMRegressor(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )


def evaluate_setup(X_emb, X_yosys, y_raw, groups, is_clean, target_name, use_emb=True, use_yosys=True):
    y_trans = transform_target(y_raw, target_name)
    gkf = GroupKFold(n_splits=N_SPLITS)
    oof_preds_trans = np.zeros(len(y_trans))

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

        if TABPFN_AVAILABLE and hasattr(model, "max_features") and len(X_train_final) > 1000:
            np.random.seed(42 + fold)
            sub_idx = np.random.choice(len(X_train_final), size=1000, replace=False)
            model.fit(X_train_final[sub_idx], y_train[sub_idx])
        else:
            model.fit(X_train_final, y_train)

        oof_preds_trans[val_idx] = model.predict(X_val_final)

    oof_preds_trans_clean = oof_preds_trans[clean_idx]
    oof_preds_raw_clean = inverse_transform_target(oof_preds_trans_clean, target_name)

    return compute_metrics(
        y_true_trans=y_trans[clean_idx],
        y_pred_trans=oof_preds_trans_clean,
        y_true_raw=y_raw[clean_idx],
        y_pred_raw=oof_preds_raw_clean,
        target_name=target_name,
    )


def main():
    parser = argparse.ArgumentParser(description="Sweep TabPFN over RTL embeddings")
    parser.add_argument("--sweep_dir", type=str, required=True, help="Path to the parent directory containing embedding experiments")
    parser.add_argument("--yosys_csv", type=str, default="data/yosys_features_2004.csv")
    parser.add_argument("--dedup_csv", type=str, default="embeddings/leakage/circuitNetv3__default/dedup.csv")
    parser.add_argument("--clean_txt", type=str, default="embeddings/leakage/circuitNetv3__default/clean_dedup.txt")
    parser.add_argument("--blind_test_txt", type=str, default="embeddings/leakage/circuitNetv3__default/strictly_clean_no_rtlcoder.txt", help="Designs to completely exclude from sweep evaluation")
    args = parser.parse_args()

    print(f"[{DEVICE.upper()}] TabPFN available: {TABPFN_AVAILABLE}")
    print(f"Сканируем директорию: {args.sweep_dir}")

    df_yosys_base = pd.read_csv(args.yosys_csv)
    
    try:
        df_groups = pd.read_csv(args.dedup_csv)
        if "id" in df_groups.columns:
            df_groups = df_groups.rename(columns={"id": "design_id"})
        df_yosys_base = pd.merge(df_yosys_base, df_groups, on="design_id", how="left")
    except FileNotFoundError:
        print(f"[!] {args.dedup_csv} не найден, используем top_module.")

    try:
        with open(args.clean_txt, "r") as f:
            clean_ids = set(line.strip() for line in f if line.strip())
    except FileNotFoundError:
        print(f"[!] {args.clean_txt} не найден!")
        clean_ids = set()

    try:
        with open(args.blind_test_txt, "r") as f:
            blind_ids = set(line.strip() for line in f if line.strip())
        print(f"[+] Загружено {len(blind_ids)} дизайнов для слепого теста (будут ИСКЛЮЧЕНЫ из валидации).")
    except FileNotFoundError:
        print(f"[!] {args.blind_test_txt} не найден! Слепой тест не будет вырезан.")
        blind_ids = set()

    sweep_paths = sorted([f.path for f in os.scandir(args.sweep_dir) if f.is_dir()])
    all_sweep_results = []

    setups = [
        ("LLM Only (PCA-32)", True, False),
        ("LLM (PCA-32) + Yosys", True, True),
    ]

    for emb_dir in sweep_paths:
        exp_name = os.path.basename(emb_dir)
        print(f"\n" + "=" * 80)
        print(f"Эксперимент: {exp_name}")
        print("=" * 80)

        try:
            X_emb_raw, y_all, ids, label_names = load_packages(emb_dir)
        except Exception as e:
            print(f"[!] Ошибка загрузки {emb_dir}: {e}")
            continue
            
        df_yosys = df_yosys_base.set_index("design_id").reindex(ids).reset_index()

        group_cols = [c for c in df_yosys.columns if "group" in c.lower()]
        if len(group_cols) > 0:
            groups_all = df_yosys[group_cols[0]].fillna(df_yosys["top_module"]).values
        else:
            groups_all = df_yosys["top_module"].fillna("unknown").values

        is_clean_all = df_yosys["design_id"].astype(str).isin(clean_ids).values
        is_blind = df_yosys["design_id"].astype(str).isin(blind_ids).values

        mask = (df_yosys["status"] == "ok").values & (~is_blind)

        X_emb = X_emb_raw[mask]
        y_all = y_all[mask]
        df_yosys = df_yosys[mask]
        groups = groups_all[mask]
        is_clean = is_clean_all[mask]

        if len(X_emb) == 0:
            print(f"[!] Нет данных после фильтрации для {exp_name}.")
            continue

        yosys_cols = ["clock_constraint", "num_wires", "num_wire_bits", "num_cells", "num_dff", "num_comb_cells", "abc_logic_depth"]
        X_yosys = df_yosys[yosys_cols].values

        for target in TARGETS:
            t_idx = list(label_names).index(target)
            y_raw = y_all[:, t_idx]
            
            for setup_name, use_emb, use_yosys in setups:
                metrics = evaluate_setup(
                    X_emb, X_yosys, y_raw, groups, is_clean,
                    target_name=target, use_emb=use_emb, use_yosys=use_yosys
                )
                all_sweep_results.append({
                    "Experiment": exp_name,
                    "Target": target,
                    "Setup": setup_name,
                    **metrics
                })
                print(
                    f"[{target.upper():12s} | {setup_name:20s}] "
                    f"R2(log): {metrics['R2 (log)']:.4f} | "
                    f"PCC(log): {metrics['PCC (log)']:.4f} | "
                    f"Spearman: {metrics['Spearman']:.4f} | "
                    f"MAPE(raw): {metrics['MAPE (raw, %)']:.2f}%"
                )

    print("\n" + "=" * 105)
    print("ИТОГОВЫЙ РЕЙТИНГ СЛОЕВ (OOF ВАЛИДАЦИЯ БЕЗ СЛЕПОГО ТЕСТА)")
    print("=" * 105)
    
    df_res = pd.DataFrame(all_sweep_results)
    if df_res.empty:
        return
        
    df_res.to_csv("embedding_sweep_validation.csv", index=False)
    
    # Сводная таблица по MAX_AT для гибрида, отсортированная по R2 (log)
    hybrid_max_at = df_res[(df_res["Target"] == "max_at") & (df_res["Setup"] == "LLM (PCA-32) + Yosys")].copy()
    hybrid_max_at = hybrid_max_at.sort_values(by="R2 (log)", ascending=False)
    
    cols = ["Experiment", "R2 (log)", "PCC (log)", "Spearman", "MAE (log)", "MAPE (raw, %)"]
    fmts = {
        "R2 (log)": "{:.4f}".format,
        "PCC (log)": "{:.4f}".format,
        "Spearman": "{:.4f}".format,
        "MAE (log)": "{:.4f}".format,
        "MAPE (raw, %)": "{:.2f}%".format,
    }
    print(hybrid_max_at[cols].to_string(index=False, formatters=fmts))
    print("=" * 105)
    print("Полный лог всех таргетов сохранен в 'embedding_sweep_validation.csv'")


if __name__ == "__main__":
    main()