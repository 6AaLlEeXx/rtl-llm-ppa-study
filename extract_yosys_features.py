import os
import re
import glob
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
from tqdm import tqdm
from embedding.pipelines.circuitnet import load_packages

EMB_DIR = "embeddings/llada-instruct-lora/circuitnet/llada_instruct"
RTL_DIRS = [
    "data/circuitNetv3/dataset_augment/RTL",
    "data/circuitNetv3/dataset/RTL"
]
OUTPUT_CSV = "data/yosys_features_2004.csv"
NUM_WORKERS = 8  # количество параллельных процессов (под Ryzen 5 5600X)


def build_rtl_index(rtl_dirs):
    """Индексирует все .v файлы в словарь: id -> (file_path, top_module, clock)"""
    index = {}
    pattern = re.compile(r"^(\d+)\.(.+?)\.([0-9.]+)\.v$")

    for d in rtl_dirs:
        if not os.path.exists(d):
            continue
        for entry in os.scandir(d):
            if entry.name.endswith(".v"):
                m = pattern.match(entry.name)
                if m:
                    design_id, top_mod, clk = m.groups()
                    index[design_id] = {
                        "path": entry.path,
                        "top": top_mod,
                        "clock": float(clk)
                    }
                else:
                    # Резервный разбор, если формат имени отличается
                    parts = entry.name[:-2].split(".")
                    if len(parts) >= 2:
                        design_id = parts[0]
                        index[design_id] = {
                            "path": entry.path,
                            "top": parts[1],
                            "clock": float(parts[2]) if len(parts) > 2 and parts[2].replace('.', '', 1).isdigit() else 10.0
                        }
    return index


def run_yosys_for_design(item):
    full_id, rtl_info = item
    design_id = full_id.split("_")[0]
    file_path = rtl_info["path"]
    top_module = rtl_info["top"]
    clock = rtl_info["clock"]

    yosys_cmd = (
        f'read_verilog "{file_path}"; '
        f'hierarchy -top {top_module}; '
        f'proc; opt; synth -top {top_module}; '
        f'abc; stat -json'
    )

    result = {
        "design_id": full_id,
        "raw_id": design_id,
        "top_module": top_module,
        "clock_constraint": clock,
        "num_wires": 0,
        "num_wire_bits": 0,
        "num_cells": 0,
        "num_dff": 0,
        "num_comb_cells": 0,
        "abc_logic_depth": 0,
        "status": "fail"
    }

    try:
        proc = subprocess.run(
            ["yosys", "-p", yosys_cmd],
            capture_output=True,
            text=True,
            timeout=180
        )
        stdout = proc.stdout

        # 1. Извлекаем глубину логики из лога ABC: lev = <число>
        abc_match = re.search(r"lev\s*=\s*(\d+)", stdout)
        if abc_match:
            result["abc_logic_depth"] = int(abc_match.group(1))

        # 2. Вырезаем JSON строго между открывающей и закрывающей скобками
        creator_idx = stdout.find('"creator"')
        if creator_idx != -1:
            start_idx = stdout.rfind('{', 0, creator_idx)
            end_idx = stdout.rfind('}')
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                json_text = stdout[start_idx:end_idx + 1]
                stat_data = json.loads(json_text)
                design_stat = stat_data.get("design", {})

                result["num_wires"] = design_stat.get("num_wires", 0)
                result["num_wire_bits"] = design_stat.get("num_wire_bits", 0)
                result["num_cells"] = design_stat.get("num_cells", 0)

                cells_by_type = design_stat.get("num_cells_by_type", {})
                dff_count = sum(cnt for c_type, cnt in cells_by_type.items() if "DFF" in c_type)
                result["num_dff"] = dff_count
                result["num_comb_cells"] = result["num_cells"] - dff_count
                result["status"] = "ok"

    except subprocess.TimeoutExpired:
        result["status"] = "timeout"
    except Exception as e:
        result["status"] = f"err: {str(e)[:30]}"

    return result


def main():
    print(f"[+] Загрузка пакетов эмбеддингов для получения точных 2004 ID...")
    _, _, ids, _ = load_packages(EMB_DIR)
    print(f"[+] Всего целевых ID: {len(ids)}")

    print(f"[+] Индексация RTL файлов...")
    rtl_index = build_rtl_index(RTL_DIRS)
    print(f"[+] Найдено уникальных RTL: {len(rtl_index)}")

    tasks = []
    missing = []
    for full_id in ids:
        raw_id = full_id.split("_")[0]
        if raw_id in rtl_index:
            tasks.append((full_id, rtl_index[raw_id]))
        else:
            missing.append(full_id)

    if missing:
        print(f"[!] Предупреждение: не найдено исходников для {len(missing)} дизайнов (пример: {missing[:5]})")
    else:
        print(f"[+] Все 2004 дизайна успешно сопоставлены с RTL файлами.")

    print(f"[+] Запуск Yosys на {len(tasks)} дизайнах через {NUM_WORKERS} потоков...")
    records = []
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {executor.submit(run_yosys_for_design, t): t[0] for t in tasks}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Yosys Synthesis"):
            records.append(future.result())

    df = pd.DataFrame(records)
    # Выравниваем порядок строго под порядок ids из эмбеддингов
    df = df.set_index("design_id").reindex(ids).reset_index()
    
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[+] Готово! Результаты сохранены в: {OUTPUT_CSV}")
    print(df["status"].value_counts())


if __name__ == "__main__":
    main()