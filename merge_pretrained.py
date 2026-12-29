
import pandas as pd
import glob
import os
import re


def merge_csvs():
    all_dfs = []

    # 1. Сначала собираем результаты LLaDA по отдельным эмбеддерам
    csv_files = glob.glob("embedding_sweep_validation_llada_*.csv")

    for file_path in csv_files:
        print(f"Processing LLaDA: {file_path}")

        match = re.search(
            r"embedding_sweep_validation_llada_(\d+)\.csv$",
            os.path.basename(file_path)
        )

        if not match:
            print(f"Cannot extract embedder ID: {file_path}")
            continue

        embedder_id = match.group(1)

        df = pd.read_csv(file_path)
        df.insert(0, "Embedder", embedder_id)

        all_dfs.append(df)

    # 2. Добавляем pretrained-результаты
    pretrained_files = glob.glob("pretrained*.csv")

    for file_path in pretrained_files:
        print(f"Processing pretrained: {file_path}")

        df = pd.read_csv(file_path)

        # Извлекаем ID из Experiment:
        # 07_all_mean -> 07
        # 17_raw_code_mean -> 17
        df["Embedder"] = df["Experiment"].str.extract(r"^(\d+)_")

        # Помечаем тип эксперимента
        df["Experiment"] = "pretrained"

        # Ставим Embedder первым столбцом
        cols = ["Embedder"] + [
            col for col in df.columns if col != "Embedder"
        ]
        df = df[cols]

        all_dfs.append(df)

    if not all_dfs:
        print("No CSV files found.")
        return

    # 3. Объединяем всё
    merged_df = pd.concat(all_dfs, ignore_index=True)

    # 4. Сохраняем
    output_name = "merged_sweep_results_llada.csv"
    merged_df.to_csv(output_name, index=False)

    print("-" * 50)
    print(f"Successfully merged {len(all_dfs)} files")
    print(f"Saved to {output_name}")
    print("-" * 50)

    # 5. Сводка
    if "Target" in merged_df.columns and "R2 (log)" in merged_df.columns:
        summary = (
            merged_df[merged_df["Target"] == "max_at"]
            .groupby("Embedder")["R2 (log)"]
            .max()
            .sort_values(ascending=False)
        )

        print("\nBest R2 (log) for max_at per Embedder:")
        print(summary)


if __name__ == "__main__":
    merge_csvs()
