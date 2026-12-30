# -*- coding: utf-8 -*-
"""A1 关键对照的 full-batch 版本（只用 M=1 与 M=∞，seed=0/1）。

目的：检查修正版 A1 中 M=1 优势消失是否与之前 FullBERT baseline 的
`max_batches_per_epoch=64` 训练步数有关。这里保留旧 A1 的 full-batch
训练方式（每 epoch 遍历全部训练 batch），仍使用 FullBERT 结构和 200 epoch。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))

import night_lib as nl
import bert4rec_lib as bl
import bert4rec_full_lib as fb

HERE = Path(__file__).resolve().parent
RESULTS_FILE = HERE / "a1_fullbert_fullbatch.json"
EPOCHS = 200
CFG = dict(
    max_len=200, d_model=128, n_heads=2, n_blocks=3, dropout=0.2,
    intermediate_size=128, max_position_embeddings=400,
    batch_size=64, lr=1e-3, epochs=EPOCHS,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="*", type=int, default=[0, 1])
    args = parser.parse_args()
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, encoding="utf-8") as f:
            out = json.load(f)
    else:
        out = {"config": CFG, "full_batch": True, "results": {}}
    ds = bl.BERTTrainDataset(f"{nl.DATA_DIR}/train/input.txt")
    for seed in args.seeds:
        for M in [1, None]:
            key = f"seed{seed}_M{'inf' if M is None else M}"
            if key in out["results"]:
                continue
            nl.set_seed(seed)
            model = fb.FullBERT4Rec(
                nl.NUM_ITEMS, max_len=CFG["max_len"], d_model=CFG["d_model"],
                n_heads=CFG["n_heads"], n_blocks=CFG["n_blocks"],
                dropout=CFG["dropout"], intermediate_size=CFG["intermediate_size"],
                max_position_embeddings=CFG["max_position_embeddings"],
            ).to(nl.DEVICE)
            loader = DataLoader(
                ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=0,
                collate_fn=lambda b, M=M: nl.collate_bert_variant(
                    b, nl.PAD, nl.MASK_ID, CFG["max_len"], window=M),
            )
            opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
            t0 = time.time()
            for ep in range(1, EPOCHS + 1):
                model.train()
                total, n = 0.0, 0
                for padded, mask_pos, mask_label in loader:
                    padded = padded.to(nl.DEVICE)
                    mask_pos = mask_pos.to(nl.DEVICE)
                    mask_label = mask_label.to(nl.DEVICE)
                    h = model(padded)
                    loss = fb.fullbert_loss(model, h, mask_pos, mask_label)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total += loss.item() * padded.size(0)
                    n += padded.size(0)
                if ep % 50 == 0:
                    print(f"  [a1_fb_full seed{seed} M={M}] ep{ep}/{EPOCHS} loss={total/max(n,1):.4f}", flush=True)
            ndcg, rec, mrr = fb.evaluate_fullbert(
                model, f"{nl.DATA_DIR}/test/input.txt",
                f"{nl.DATA_DIR}/test/output.txt", nl.DEVICE)
            out["results"][key] = {
                "ndcg": ndcg, "recall": rec, "mrr": mrr, "M": M,
                "epochs": EPOCHS, "seed": seed, "full_batch": True,
                "time_min": (time.time() - t0) / 60,
            }
            with open(RESULTS_FILE, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
            print(f"  [a1_fb_full seed{seed} M={M}] NDCG@10={ndcg:.4f} saved", flush=True)
    print("A1 FULLBERT FULLBATCH DONE", flush=True)


if __name__ == "__main__":
    main()
