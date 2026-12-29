import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from catboost import CatBoostRegressor
from embedding.pipelines.circuitnet import load_packages

EMB_DIR = "embeddings/llada-instruct-lora/circuitnet/llada_instruct"
YOSYS_CSV = "data/yosys_features_2004.csv"
TARGETS = ["power_total", "max_at", "tns"]
N_SPLITS = 5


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


def compute_metrics(y_true, y_pred, target_name):
    if np.std(y_pred) < 1e-9 or np.std(y_true) < 1e-9:
        pcc = 0.0
    else:
        pcc, _ = pearsonr(y_true, y_pred)

    if target_name == "tns":
        mask = np.abs(y_true) > 1e-3
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0 if mask.sum() > 0 else np.nan
    else:
        mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100.0

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    return {"PCC": pcc, "MAPE_%": mape, "R2": r2, "MAE": mae, "RMSE": rmse}


def evaluate_setup(X_emb, X_yosys, y_raw, groups, target_name, pca_dim=None, use_emb=True, use_yosys=True):
    y_trans = transform_target(y_raw, target_name)
    gkf = GroupKFold(n_splits=N_SPLITS)
    oof_preds_trans = np.zeros(len(y_trans))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_emb, y_trans, groups=groups)):
        parts_train = []
        parts_val = []

        if use_emb and pca_dim is not None:
            scaler = StandardScaler()
            X_emb_tr_scaled = scaler.fit_transform(X_emb[train_idx])
            X_emb_va_scaled = scaler.transform(X_emb[val_idx])

            pca = PCA(n_components=pca_dim, random_state=42)
            parts_train.append(pca.fit_transform(X_emb_tr_scaled))
            parts_val.append(pca.transform(X_emb_va_scaled))

        if use_yosys:
            parts_train.append(X_yosys[train_idx])
            parts_val.append(X_yosys[val_idx])

        X_train_final = np.hstack(parts_train)
        X_val_final = np.hstack(parts_val)

        y_train = y_trans[train_idx]
        y_val = y_trans[val_idx]

        model = CatBoostRegressor(
            iterations=1000,
            learning_rate=0.03,
            depth=6,
            loss_function="RMSE",
            random_seed=42,
            verbose=0
        )
        model.fit(X_train_final, y_train, eval_set=(X_val_final, y_val), early_stopping_rounds=50)
        oof_preds_trans[val_idx] = model.predict(X_val_final)

    oof_preds_orig = inverse_transform_target(oof_preds_trans, target_name)
    return compute_metrics(y_raw, oof_preds_orig, target_name)


def main():
    print("[1/3] Загрузка данных и очистка...")
    X_emb_raw, y_all, ids, label_names = load_packages(EMB_DIR)

    df_yosys = pd.read_csv(YOSYS_CSV)
    df_yosys = df_yosys.set_index("design_id").reindex(ids).reset_index()

    mask = (df_yosys["status"] == "ok").values
    print(f"[+] Валидных дизайнов: {mask.sum()} из {len(mask)}")

    X_emb = X_emb_raw[mask]
    y_all = y_all[mask]
    df_yosys = df_yosys[mask]
    groups = df_yosys["top_module"].fillna("unknown").values

    yosys_cols = [
        "clock_constraint", "num_wires", "num_wire_bits",
        "num_cells", "num_dff", "num_comb_cells", "abc_logic_depth"
    ]
    X_yosys = df_yosys[yosys_cols].values

    setups = [
        ("LLM Only (PCA-16)", 16, True, False),
        ("LLM Only (PCA-32)", 32, True, False),
        ("Yosys Only", None, False, True),
        ("LLM (PCA-8) + Yosys", 8, True, True),
        ("LLM (PCA-16) + Yosys", 16, True, True),
        ("LLM (PCA-32) + Yosys", 32, True, True),
    ]

    all_results = []

    print("[2/3] Запуск экспериментов...")
    for target in TARGETS:
        t_idx = list(label_names).index(target)
        y_raw = y_all[:, t_idx]
        print(f"\n>>> Таргет: {target.upper()} <<<")

        for setup_name, pca_dim, use_emb, use_yosys in setups:
            metrics = evaluate_setup(
                X_emb, X_yosys, y_raw, groups,
                target_name=target,
                pca_dim=pca_dim,
                use_emb=use_emb,
                use_yosys=use_yosys
            )
            all_results.append({"Target": target, "Setup": setup_name, **metrics})
            print(f"  [{setup_name:22s}] PCC: {metrics['PCC']:.4f} | MAPE: {metrics['MAPE_%']:.2f}% | MAE: {metrics['MAE']:.4f}")

    print("\n" + "=" * 95)
    print("ИТОГОВЫЙ СВОДНЫЙ ОТЧЕТ С ДЕЛЬТАМИ К БЕЙЗЛАЙНУ YOSYS")
    print("=" * 95)
    res_df = pd.DataFrame(all_results)

    for target in TARGETS:
        print(f"\n==================== {target.upper()} ====================")
        sub = res_df[res_df["Target"] == target].copy()
        base_row = sub[sub["Setup"] == "Yosys Only"]
        if base_row.empty:
            continue

        bp, bm, brmse, bmape, br2 = base_row[["PCC", "MAE", "RMSE", "MAPE_%", "R2"]].values[0]

        sub["Δ PCC (%)"] = ((sub["PCC"] - bp) / (abs(bp) + 1e-9)) * 100.0
        sub["Δ MAE (%)"] = ((bm - sub["MAE"]) / (bm + 1e-9)) * 100.0
        sub["Δ RMSE (%)"] = ((brmse - sub["RMSE"]) / (brmse + 1e-9)) * 100.0
        sub["Δ MAPE (%)"] = ((bmape - sub["MAPE_%"]) / (bmape + 1e-9)) * 100.0
        sub["Δ R2 (abs)"] = sub["R2"] - br2

        cols = ["Setup", "PCC", "Δ PCC (%)", "MAPE_%", "Δ MAPE (%)", "MAE", "Δ MAE (%)", "R2", "Δ R2 (abs)"]
        fmts = {
            "PCC": "{:.4f}".format, "Δ PCC (%)": "{:+.2f}%".format,
            "MAPE_%": "{:.2f}%".format, "Δ MAPE (%)": "{:+.2f}%".format,
            "MAE": "{:.4f}".format, "Δ MAE (%)": "{:+.2f}%".format,
            "R2": "{:.4f}".format, "Δ R2 (abs)": "{:+.4f}".format,
        }
        print(sub[cols].to_string(index=False, formatters=fmts))
    print("=" * 95)


if __name__ == "__main__":
    main()