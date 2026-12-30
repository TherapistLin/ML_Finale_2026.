# -*- coding: utf-8 -*-
"""B4（单 mask + shuffle future）的 FullBERT 修正版。"""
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

RESULTS_FILE = Path(__file__).resolve().parent / "b4_fullbert_results_seed1.json"
EPOCHS = 200
MAX_BATCHES = 64
SEED = 1
CFG = dict(
    max_len=200, d_model=128, n_heads=2, n_blocks=3, dropout=0.2,
    intermediate_size=128, max_position_embeddings=400,
    batch_size=64, max_batches_per_epoch=MAX_BATCHES, lr=1e-3,
    epochs=EPOCHS, seed=SEED,
)


def main():
    nl.set_seed(SEED)
    model = fb.FullBERT4Rec(
        nl.NUM_ITEMS, max_len=CFG["max_len"], d_model=CFG["d_model"],
        n_heads=CFG["n_heads"], n_blocks=CFG["n_blocks"],
        dropout=CFG["dropout"], intermediate_size=CFG["intermediate_size"],
        max_position_embeddings=CFG["max_position_embeddings"],
    ).to(nl.DEVICE)
    ds = bl.BERTTrainDataset(f"{nl.DATA_DIR}/train/input.txt")
    loader = DataLoader(
        ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=0,
        collate_fn=lambda b: bl.collate_single_mask(
            b, nl.PAD, nl.MASK_ID, CFG["max_len"], future_mode="shuffle"),
    )
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        total, n = 0.0, 0
        for bi, (padded, mask_pos, mask_label) in enumerate(loader):
            if bi >= MAX_BATCHES:
                break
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
            print(f"  [b4_fb] ep{ep}/{EPOCHS} loss={total/max(n,1):.4f}", flush=True)
    ndcg, rec, mrr = fb.evaluate_fullbert(
        model, f"{nl.DATA_DIR}/test/input.txt", f"{nl.DATA_DIR}/test/output.txt", nl.DEVICE)
    out = {"config": CFG, "ndcg": ndcg, "recall": rec, "mrr": mrr,
           "epochs": EPOCHS, "seed": SEED, "time_min": (time.time() - t0) / 60,
           "max_batches_per_epoch": MAX_BATCHES}
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("B4 FULLBERT DONE", flush=True)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
