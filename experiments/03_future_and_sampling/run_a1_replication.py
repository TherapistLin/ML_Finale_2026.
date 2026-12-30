# -*- coding: utf-8 -*-
"""A1 复验：在不同 seed 下重跑未来窗口 M 扫描。

用法:
    python run_a1_replication.py 1          # seed=1
    python run_a1_replication.py 1 2        # seed=1,2（在同一个进程中顺序跑）
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))

import night_lib as nl

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "night_models"
EPOCHS = 200
M_VALUES = [0, 1, 2, 3, 5, 8, None]   # None = M=∞ (baseline)


def run_seed(seed, epochs=EPOCHS):
    out_file = HERE / f"a1_replication_seed{seed}.json"
    if out_file.exists():
        with open(out_file, encoding="utf-8") as f:
            out = json.load(f)
    else:
        out = {"seed": seed, "epochs": epochs, "config": nl.CFG, "results": {}}
    for M in M_VALUES:
        key = "bert_single_bi" if M is None else f"a1_window_{M}"
        if key in out["results"]:
            continue
        save_path = None
        if M is None:
            save_path = str(MODEL_DIR / f"bert_single_bi_seed{seed}.pt")
        model, m = nl.train_eval_bert_variant(
            f"a1_seed{seed}_M{'inf' if M is None else M}",
            lambda b, M=M: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID,
                                                   nl.CFG["max_len"], window=M),
            epochs, future_mode="bi", seed=seed, save_path=save_path, log_every=50)
        out["results"][key] = {**m, "M": M, "epochs": epochs, "seed": seed}
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"  saved {key} to {out_file.name}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="*", type=int, default=[1])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    seeds = args.seeds or [1]
    if args.epochs != EPOCHS:
        print("WARNING: epochs differs from standard 200:", args.epochs)
    for seed in seeds:
        t0 = time.time()
        run_seed(seed, epochs=args.epochs)
        print(f"SEED {seed} DONE in {(time.time()-t0)/60:.1f} min", flush=True)
    print("ALL DONE", flush=True)
