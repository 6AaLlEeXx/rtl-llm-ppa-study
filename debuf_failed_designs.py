import os
import glob
import subprocess
import pandas as pd

CSV_PATH = "data/yosys_features_2004.csv"
RTL_DIRS = [
    "data/circuitNetv3/dataset_augment/RTL",
    "data/circuitNetv3/dataset/RTL"
]

# 1. Загружаем упавшие дизайны
df = pd.read_csv(CSV_PATH)
failed_df = df[df["status"] != "ok"]
print(f"[+] Найдено проблемных дизайнов: {len(failed_df)}\n")

# 2. Индексируем пути к файлам по raw_id
file_map = {}
for d in RTL_DIRS:
    if not os.path.exists(d):
        continue
    for path in glob.glob(f"{d}/*.v"):
        fname = os.path.basename(path)
        raw_id = fname.split(".")[0]
        file_map[raw_id] = path

# 3. Диагностика каждого дизайна
for _, row in failed_df.iterrows():
    full_id = str(row["design_id"])
    raw_id = str(row["raw_id"])
    top = str(row["top_module"])
    prev_status = row["status"]

    print("=" * 70)
    print(f"Дизайн: {full_id} | Top module: {top} | Предыдущий статус: {prev_status}")

    file_path = file_map.get(raw_id)
    if not file_path:
        print("  -> ОШИБКА: Исходный .v файл не найден на диске!")
        continue

    print(f"  -> Файл: {file_path}")

    yosys_cmd = (
        f'read_verilog "{file_path}"; '
        f'hierarchy -top {top}; '
        f'proc; opt; synth -top {top}; '
        f'abc; stat -json'
    )

    try:
        # Для 3822_lcd ставим тайм-аут побольше, чтобы проверить, досчитает ли
        proc = subprocess.run(
            ["yosys", "-p", yosys_cmd],
            capture_output=True,
            text=True,
            timeout=120
        )
        
        errors = [line for line in (proc.stderr + proc.stdout).splitlines() if "ERROR" in line]
        warnings = [line for line in (proc.stderr + proc.stdout).splitlines() if "Warning" in line]

        if errors:
            print("  -> Найдена ошибка компиляции:")
            for err in errors[:5]:
                print(f"     [!] {err}")
        elif proc.returncode != 0:
            print(f"  -> Yosys завершился с кодом {proc.returncode}, хвост лога:")
            for line in proc.stdout.splitlines()[-6:]:
                print(f"     | {line}")
        else:
            print("  -> УСПЕХ: При одиночном запуске прогон завершился без ошибок!")

    except subprocess.TimeoutExpired:
        print("  -> ТАЙМАУТ: Схема слишком тяжелая, не уложилась даже в 120 секунд.")
    except Exception as e:
        print(f"  -> Исключение: {e}")

print("=" * 70)