# -*- coding: utf-8 -*-
"""优先级 3: ReChorus 上再跑 3 个序列推荐算法 × 2 个数据集对比。

算法: GRU4Rec / NARM / Caser (与已跑过的 SASRec/gSASRec 区分)
数据集: Grocery_and_Gourmet_Food (内置) / ML1M (自备)
统一: 全量排序 (test_all=1), num_workers=0 (避免 pickle 崩溃), 10 epoch 早停。
"""
import subprocess, os, re
from pathlib import Path

PY = r"D:\College\Phase_5\ML_Experiment\ML_Finale\.venv\Scripts\python.exe"
SRC = Path(r"D:\College\Phase_5\ML_Experiment\ML_Finale\reference\ReChorus\src")
LOG = Path(r"D:\College\Phase_5\ML_Experiment\ML_Finale\reference\ReChorus\log")

MODELS = ["GRU4Rec", "NARM", "Caser"]
DATASETS = ["Grocery_and_Gourmet_Food", "ML1M"]

COMMON = [
    "--path", "../data/", "--gpu", "0",
    "--batch_size", "256", "--eval_batch_size", "512",
    "--lr", "0.001", "--epoch", "10", "--early_stop", "5",
    "--test_all", "1", "--topk", "5,10", "--metric", "NDCG,HR",
    "--num_workers", "0",
]


def latest_log(model_name):
    d = LOG / model_name
    files = sorted(d.glob("*.txt"), key=os.path.getmtime, reverse=True)
    return files[0] if files else None


def parse_test_result(logfile):
    txt = logfile.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"Test After Training: \((.*?)\)", txt)
    return m.group(1) if m else "(not found)"


results = []
for model in MODELS:
    for ds in DATASETS:
        label = f"{model}@{ds}"
        cmd = [PY, "main.py", "--model_name", model, "--dataset", ds] + COMMON
        print(f"\n===== {label} =====", flush=True)
        r = subprocess.run(cmd, cwd=str(SRC))
        logfile = latest_log(model)
        res = parse_test_result(logfile) if logfile else "(no log)"
        results.append((label, res))
        print(f"[{label}] {res}", flush=True)

print("\n\n========== 优先级 3 汇总 ==========")
for label, res in results:
    print(f"{label:28s}  {res}")
with open("rechorus_extra_results.txt", "w", encoding="utf-8") as f:
    for label, res in results:
        f.write(f"{label}\t{res}\n")
print("saved rechorus_extra_results.txt")
