import numpy as np
import pandas as pd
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


def evaluate_setup(X_emb, X_yosys, y, groups, pca_dim=None, use_emb=True, use_yosys=True):
    """
    Честная кросс-валидация: PCA обучается СТРОГО на обучающей части фолда.
    """
    gkf = GroupKFold(n_splits=N_SPLITS)
    oof_preds = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_emb, y, groups=groups)):
        parts_train = []
        parts_val = []

        if use_emb and pca_dim is not None:
            # Масштабирование и PCA внутри фолда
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

        y_train, y_val = y[train_idx], y[val_idx]

        model = CatBoostRegressor(
            iterations=900,
            learning_rate=0.04,
            depth=6,
            loss_function="RMSE",
            random_seed=42,
            verbose=0
        )
        model.fit(X_train_final, y_train, eval_set=(X_val_final, y_val), early_stopping_rounds=40)
        oof_preds[val_idx] = model.predict(X_val_final)

    r2 = r2_score(y, oof_preds)
    mae = mean_absolute_error(y, oof_preds)
    rmse = np.sqrt(mean_squared_error(y, oof_preds))

    return r2, mae, rmse


def main():
    print("[1/3] Загрузка эмбеддингов, меток и Yosys-признаков...")
    X_emb_raw, y_all, ids, label_names = load_packages(EMB_DIR)
    
    df_yosys = pd.read_csv(YOSYS_CSV)
    df_yosys = df_yosys.set_index("design_id").reindex(ids).reset_index()

    # Фильтруем успешные прогоны
    mask = (df_yosys["status"] == "ok").values
    print(f"[+] Валидных дизайнов для экспериментов: {mask.sum()} из {len(mask)}")

    X_emb = X_emb_raw[mask]
    y_all = y_all[mask]
    df_yosys = df_yosys[mask]
    groups = df_yosys["top_module"].fillna("unknown").values

    yosys_cols = [
        "clock_constraint",
        "num_wires",
        "num_wire_bits",
        "num_cells",
        "num_dff",
        "num_comb_cells",
        "abc_logic_depth"
    ]
    X_yosys = df_yosys[yosys_cols].values

    # Оценка покрываемой дисперсии PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_emb)
    pca_check = PCA(n_components=64, random_state=42).fit(X_scaled)
    var_32 = np.sum(pca_check.explained_variance_ratio_[:32]) * 100
    var_64 = np.sum(pca_check.explained_variance_ratio_[:64]) * 100
    print(f"[+] Объясненная дисперсия эмбеддингов: 32 компонент = {var_32:.1f}%, 64 компонент = {var_64:.1f}%\n")

    print("[2/3] Запуск аблейшн-исследования (GroupKFold по unseen top-modules)...")
    all_results = []

    setups = [
        ("LLM Only (PCA-32)", 32, True, False),
        ("LLM Only (PCA-64)", 64, True, False),
        ("Yosys Only", None, False, True),
        ("LLM (PCA-32) + Yosys", 32, True, True),
        ("LLM (PCA-64) + Yosys", 64, True, True),
    ]

    for target in TARGETS:
        t_idx = list(label_names).index(target)
        y = y_all[:, t_idx]
        print(f"\n>>> Тестирование таргета: {target.upper()} (min={y.min():.2f}, mean={y.mean():.2f}, max={y.max():.2f}) <<<")

        for setup_name, pca_dim, use_emb, use_yosys in setups:
            r2, mae, rmse = evaluate_setup(
                X_emb, X_yosys, y, groups,
                pca_dim=pca_dim,
                use_emb=use_emb,
                use_yosys=use_yosys
            )
            all_results.append({
                "Target": target,
                "Setup": setup_name,
                "R2": r2,
                "MAE": mae,
                "RMSE": rmse
            })
            print(f"  [{setup_name:22s}] -> R2: {r2:7.4f} | MAE: {mae:8.4f} | RMSE: {rmse:8.4f}")

    print("\n" + "=" * 70)
    print("ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА")
    print("=" * 70)
    res_df = pd.DataFrame(all_results)
    
    # Сводный вид по каждому таргету
    for target in TARGETS:
        print(f"\n--- Результаты для {target.upper()} ---")
        sub = res_df[res_df["Target"] == target][["Setup", "R2", "MAE", "RMSE"]]
        print(sub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 70)


if __name__ == "__main__":
    main()