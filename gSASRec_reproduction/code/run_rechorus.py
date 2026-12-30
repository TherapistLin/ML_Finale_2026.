# -*- coding: utf-8 -*-
"""用 ReChorus 跑三个实验: SASRec(BPR) / gSASRec(t=0,BCE) / gSASRec(t=0.75,gBCE,256负样本),
并在 MovieLens-1M 上汇总对比结果。
"""
import subprocess, sys, os, re
from pathlib import Path

PY = r"D:\College\Phase_5\ML_Experiment\ML_Finale\.venv\Scripts\python.exe"
SRC = Path(r"D:\College\Phase_5\ML_Experiment\ML_Finale\reference\ReChorus\src")
LOG = Path(r"D:\College\Phase_5\ML_Experiment\ML_Finale\reference\ReChorus\log")

COMMON = [
    "--dataset", "ML1M", "--path", "../data/", "--gpu", "0",
    "--emb_size", "64", "--num_layers", "1", "--num_heads", "1",
    "--history_max", "50", "--dropout", "0.2",
    "--batch_size", "512", "--eval_batch_size", "512",
    "--lr", "0.001", "--epoch", "10", "--early_stop", "5",
    "--test_all", "1", "--topk", "1,5,10", "--metric", "NDCG,HR",
]

RUNS = [
    ("SASRec(BPR)",   ["--model_name", "SASRec",  "--num_neg", "1"]),
    ("SASRec(BCE)",   ["--model_name", "gSASRec", "--num_neg", "1", "--gbce_t", "0"]),
    ("gSASRec(gBCE)", ["--model_name", "gSASRec", "--num_neg", "256", "--gbce_t", "0.75"]),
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
for i, (label, model_args) in enumerate(RUNS):
    model_name = model_args[model_args.index("--model_name") + 1]
    cmd = [PY, "main.py"] + model_args + COMMON
    print(f"\n===== [{i+1}/3] {label} =====", flush=True)
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(SRC))
    logfile = latest_log(model_name)
    test_res = parse_test_result(logfile) if logfile else "(no log)"
    results.append((label, test_res))
    print(f"[{label}] test result: {test_res}", flush=True)

print("\n\n========== 汇总 ==========")
for label, res in results:
    print(f"{label:16s}  {res}")
