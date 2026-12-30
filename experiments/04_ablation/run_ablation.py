# -*- coding: utf-8 -*-
"""重跑消融实验: k (负样本数) 和 t (校准参数) 对 gSASRec 的影响。

k 消融: gbce_t=0.75, num_neg ∈ {1,4,16,64,128}  (256 用已有 0.1791)
t 消融: num_neg=256, gbce_t ∈ {0.0,0.25,0.5,1.0}  (0.75 用已有 0.1791)
输出 ablation_results.json (含已有值), 供画图。
"""
import subprocess, re, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "ablation_results.json"
PY = sys.executable
SRC = ROOT / "reference" / "ReChorus" / "src"
LOG = ROOT / "reference" / "ReChorus" / "log"


def run_one(num_neg, gbce_t):
    nw = "5" if num_neg <= 16 else "0"
    cmd = [PY, "main.py", "--model_name", "gSASRec", "--dataset", "ML1M",
           "--path", "../data/", "--gpu", "0",
           "--emb_size", "64", "--num_layers", "1", "--num_heads", "1",
           "--history_max", "50", "--dropout", "0.2",
           "--batch_size", "512", "--eval_batch_size", "512",
           "--lr", "0.001", "--epoch", "10", "--early_stop", "5",
           "--test_all", "1", "--topk", "5,10", "--metric", "NDCG,HR",
           "--num_neg", str(num_neg), "--gbce_t", str(gbce_t),
           "--num_workers", nw]
    r = subprocess.run(cmd, cwd=str(SRC))
    # 找最新 log 并解析
    d = LOG / "gSASRec"
    files = sorted(d.glob("*.txt"), key=os.path.getmtime, reverse=True)
    logfile = files[0] if files else None
    if logfile:
        txt = logfile.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"Test After Training: \((.*?)\)", txt)
        res = m.group(1) if m else "(not found)"
    else:
        res = "(no log)"
    # 提取 NDCG@10
    m = re.search(r"NDCG@10:([\d.]+)", res)
    ndcg10 = float(m.group(1)) if m else None
    return res, ndcg10


if __name__ == "__main__":
    results = {"k_ablation": {}, "t_ablation": {}}
    # k 消融 (t=0.75 固定)
    for k in [1, 4, 16, 64, 128]:
        print(f"k={k} t=0.75 ...", flush=True)
        res, ndcg = run_one(k, 0.75)
        results["k_ablation"][str(k)] = ndcg
        print(f"  k={k}: NDCG@10={ndcg}", flush=True)
    # 已有值
    results["k_ablation"]["256"] = 0.1791

    # t 消融 (k=256 固定)
    for t in [0.0, 0.25, 0.5, 1.0]:
        print(f"t={t} k=256 ...", flush=True)
        res, ndcg = run_one(256, t)
        results["t_ablation"][str(t)] = ndcg
        print(f"  t={t}: NDCG@10={ndcg}", flush=True)
    results["t_ablation"]["0.75"] = 0.1791

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("DONE", json.dumps(results))
