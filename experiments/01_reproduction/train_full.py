# -*- coding: utf-8 -*-
"""gSASRec 完整规模复现 (论文配置: k=256, t=0.75, emb=128, seq=200)。

用法: python train_full.py [epochs]
在 GPU 上训练 SASRec (BCE, k=1) 与 gSASRec (gBCE, k=256), 输出测试集指标与对比图。
"""
import sys, json, time
from pathlib import Path
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))

import gsasrec_lib as lib

OUT = Path(__file__).resolve().parent
DATA_DIR = str(ROOT / "reference" / "gSASRec-pytorch" / "datasets" / "ml1m")
NUM_ITEMS = 3416
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 论文完整配置 (config_ml1m.py / config_ml1m_sasrec.py)
CFG = dict(d_model=128, n_heads=1, n_blocks=2, dropout=0.5, max_len=200,
           batch_size=64, lr=1e-3, eval_batch_size=256)

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
K, T = 256, 0.75   # gSASRec: 256 个负样本, 校准参数 0.75

print(f"device={DEVICE}  epochs={EPOCHS}  cfg={CFG}", flush=True)
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB)", flush=True)


def train(k, t, epochs):
    model = lib.SASRec(NUM_ITEMS, max_len=CFG["max_len"], d_model=CFG["d_model"],
                       n_heads=CFG["n_heads"], n_blocks=CFG["n_blocks"],
                       dropout=CFG["dropout"], tie_emb=False).to(DEVICE)
    tr, va, te = lib.build_dataloaders(DATA_DIR, CFG["batch_size"], CFG["max_len"],
                                       k, CFG["eval_batch_size"], NUM_ITEMS)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    for ep in range(epochs):
        t0 = time.time()
        loss = lib.train_epoch(model, tr, NUM_ITEMS, k, t, opt, DEVICE)
        print(f"  ep{ep+1}/{epochs} loss={loss:.4f} ({time.time()-t0:.1f}s)", flush=True)
    ndcg, rec, mrr = lib.evaluate(model, te, NUM_ITEMS, DEVICE, topk=10)
    return model, {"ndcg": ndcg, "recall": rec, "mrr": mrr}


def plot(sas, gsas, beta_g, path="overconfidence_full.png"):
    with open(Path(DATA_DIR) / "test" / "input.txt", encoding="utf-8") as f:
        seq = list(map(int, f.readline().split()))
    pad = NUM_ITEMS + 1; m = CFG["max_len"]
    seq = seq[-m:] if len(seq) > m else [pad] * (m - len(seq)) + seq
    _, ps = lib.ranked_probs(sas, seq, NUM_ITEMS, None, 50)
    _, pg = lib.ranked_probs(gsas, seq, NUM_ITEMS, beta_g, 50)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(range(1, 51), ps, "o-", ms=3, color="tab:blue")
    axes[0].axhline(1.0, color="red", ls="--", lw=1)
    axes[0].set_title("SASRec (BCE, k=1)")
    axes[0].set_ylim(0, 1.12); axes[0].grid(alpha=0.3); axes[0].set_xlabel("rank")
    axes[1].plot(range(1, 51), pg, "s-", ms=3, color="tab:green")
    axes[1].set_title(f"gSASRec (gBCE, k=256, beta={beta_g:.3f})")
    axes[1].set_ylim(0, 1.12); axes[1].grid(alpha=0.3); axes[1].set_xlabel("rank")
    fig.suptitle("Overconfidence (full config, MovieLens-1M)", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=110)
    print(f"saved {path}")


if __name__ == "__main__":
    t0 = time.time()
    print("== train SASRec (BCE, k=1, t=0) ==", flush=True)
    sas, sas_r = train(1, 0.0, EPOCHS)
    print("== train gSASRec (gBCE, k=256, t=0.75) ==", flush=True)
    gsas, gsas_r = train(K, T, EPOCHS)
    beta_g = lib.beta_from_t(T, K, NUM_ITEMS)
    plot(sas, gsas, beta_g, path=str(OUT / "overconfidence_full.png"))
    res = {"epochs": EPOCHS, "config": CFG, "K": K, "T": T, "beta_g": beta_g,
           "sasrec": sas_r, "gsasrec": gsas_r}
    with open(OUT / "results_full.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("RESULTS", json.dumps(res), flush=True)
    print(f"total {time.time()-t0:.1f}s")
