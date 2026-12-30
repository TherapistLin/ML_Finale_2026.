# -*- coding: utf-8 -*-
"""Lookahead-K 的 FullBERT 修正版。

- 标准 BERT4Rec 的 20% mask（每条最多 20 个），seed=0，200 epoch。
- 与修正后的 FullBERT baseline 训练协议一致：batch=64，每 epoch 最多 64 个 batch，
  Adam lr=1e-3。固定 200 epoch，不做早停（与旧 Lookahead-K 设置相同）。
- K=0,1,2,3,5,8 为有限未来窗口；K=None 为完整的 FullBERT BERT4Rec。
- 训练和推理使用相同的 lookahead 掩码。
"""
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
RESULTS_FILE = HERE / "lookahead_fullbert_results.json"
K_VALUES = [0, 1, 2, 3, 5, 8, None]
EPOCHS = 200
MAX_BATCHES = 64
SEED = 0
CFG = dict(
    max_len=200, d_model=128, n_heads=2, n_blocks=3, dropout=0.2,
    intermediate_size=128, max_position_embeddings=400,
    mask_ratio=0.2, max_predictions_per_seq=20,
    batch_size=64, max_batches_per_epoch=MAX_BATCHES, lr=1e-3,
    epochs=EPOCHS, seed=SEED,
)


def load_results():
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"config": CFG, "results": {}}


def save_results(res):
    tmp = str(RESULTS_FILE) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    Path(tmp).replace(RESULTS_FILE)


def main():
    res = load_results()
    R = res["results"]
    ds = bl.BERTTrainDataset(f"{nl.DATA_DIR}/train/input.txt")
    for K in K_VALUES:
        key = "k_inf" if K is None else f"k_{K}"
        if key in R:
            continue
        nl.set_seed(SEED)
        model = fb.FullBERT4Rec(
            nl.NUM_ITEMS, max_len=CFG["max_len"], d_model=CFG["d_model"],
            n_heads=CFG["n_heads"], n_blocks=CFG["n_blocks"],
            dropout=CFG["dropout"], intermediate_size=CFG["intermediate_size"],
            max_position_embeddings=CFG["max_position_embeddings"],
        ).to(nl.DEVICE)
        loader = DataLoader(
            ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=0,
            collate_fn=lambda b: fb.collate_fullbert_mask(
                b, nl.PAD, nl.MASK_ID, CFG["max_len"],
                mask_ratio=CFG["mask_ratio"],
                max_predictions_per_seq=CFG["max_predictions_per_seq"]),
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
                h = model(padded, lookahead=K)
                loss = fb.fullbert_loss(model, h, mask_pos, mask_label)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * padded.size(0)
                n += padded.size(0)
            if ep % 50 == 0:
                print(f"  [lookahead_fb K={K}] ep{ep}/{EPOCHS} loss={total/max(n,1):.4f}", flush=True)
        ndcg, rec, mrr = fb.evaluate_fullbert(
            model, f"{nl.DATA_DIR}/test/input.txt",
            f"{nl.DATA_DIR}/test/output.txt", nl.DEVICE, lookahead=K)
        R[key] = {
            "ndcg": ndcg, "recall": rec, "mrr": mrr, "K": K,
            "epochs": EPOCHS, "seed": SEED, "lookahead": K,
            "time_min": (time.time() - t0) / 60,
            "max_batches_per_epoch": MAX_BATCHES,
        }
        save_results(res)
        print(f"  [lookahead_fb K={K}] NDCG@10={ndcg:.4f} saved", flush=True)
    print("LOOKAHEAD FULLBERT DONE", flush=True)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
