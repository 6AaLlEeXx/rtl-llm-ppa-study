import numpy as np
import pandas as pd
from embedding.pipelines.circuitnet import load_packages

def analyze_dataset(emb_path):
    print(f"Загрузка пакетов из: {emb_path}...")
    X, y, ids, names = load_packages(emb_path)
    
    # 1. Базовая статистика
    print(f"\n[+] Успешно загружено дизайнов: {len(ids)}")
    print(f"[+] Размерность матрицы эмбеддингов (X): {X.shape}")
    print(f"[+] Размерность матрицы таргетов (y): {y.shape}")
    
    # 2. Создаем DataFrame для удобного анализа таргетов
    df = pd.DataFrame(y, columns=names)
    df.insert(0, 'design_id', ids)
    
    # 3. Смотрим распределение метрик
    print("\n--- Статистика по целевым метрикам ---")
    # Транспонируем describe для красивого вывода
    stats = df[names].describe().T[['mean', 'std', 'min', '50%', 'max']]
    print(stats.to_string(float_format=lambda x: f"{x:.4f}"))
    
    # 4. Ищем битые/нулевые таргеты
    print("\n--- Проверка на аномалии ---")
    for col in names:
        zeros = (df[col] == 0).sum()
        nans = df[col].isna().sum()
        if zeros > 0 or nans > 0:
            print(f"ВНИМАНИЕ! {col:15s}: Нулей = {zeros}, NaN = {nans}")
            
    # 5. Корреляции Пирсона между таргетами
    print("\n--- Корреляция метрик между собой ---")
    corr = df[names].corr()
    print(corr.to_string(float_format=lambda x: f"{x:.2f}"))

if __name__ == "__main__":
    # Укажи путь к папке с твоими сгенерированными .npz
    EMB_DIR = "embeddings/llada-instruct-lora/circuitnet/llada_instruct"
    analyze_dataset(EMB_DIR)