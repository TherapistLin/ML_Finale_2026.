# -*- coding: utf-8 -*-
"""A1 未来窗口实验的 FullBERT 修正版。

与旧 A1 设置一致：single-mask Cloze，M in {0,1,2,3,5,8,None}，200 epoch，
训练 batch_size=64、seed 由命令行给出。区别是 BERT 结构换成 gSASRec 官方
FullBERT（3 层、2 heads、hidden 128、dropout 0.2、GELU/Post-LN、MLM head）。

为与修正后的 FullBERT baseline 训练协议一致，每个 epoch 最多 64 个 batch
（官方 max_batches_per_epoch=64）。不做早停，固定 200 epoch；测试集评测。

用法（项目根目录）:
    python experiments/03_future_and_sampling/run_a1_fullbert.py 0
    python experiments/03_future_and_sampling/run_a1_fullbert.py 1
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
M_VALUES = [0, 1, 2, 3, 5, 8, None]
EPOCHS = 200
MAX_BATCHES = 64
CFG = dict(
    max_len=200, d_model=128, n_heads=2, n_blocks=3, dropout=0.2,
    intermediate_size=128, max_position_embeddings=400,
    batch_size=64, max_batches_per_epoch=MAX_BATCHES, lr=1e-3,
    epochs=EPOCHS,
)


def run_seed(seed):
    out_file = HERE / f"a1_fullbert_seed{seed}.json"
    if out_file.exists():
        with open(out_file, encoding="utf-8") as f:
            out = json.load(f)
    else:
        out = {"seed": seed, "epochs": EPOCHS, "config": CFG, "results": {}}
    ds = bl.BERTTrainDataset(f"{nl.DATA_DIR}/train/input.txt")
    for M in M_VALUES:
        key = "bert_single_bi" if M is None else f"a1_window_{M}"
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
                print(f"  [a1_fb seed{seed} M={M}] ep{ep}/{EPOCHS} loss={total/max(n,1):.4f}", flush=True)
        ndcg, rec, mrr = fb.evaluate_fullbert(
            model, f"{nl.DATA_DIR}/test/input.txt",
            f"{nl.DATA_DIR}/test/output.txt", nl.DEVICE)
        out["results"][key] = {
            "ndcg": ndcg, "recall": rec, "mrr": mrr, "M": M,
            "epochs": EPOCHS, "seed": seed, "time_min": (time.time() - t0) / 60,
            "max_batches_per_epoch": MAX_BATCHES,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"  [a1_fb seed{seed} M={M}] NDCG@10={ndcg:.4f} saved", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, nargs="?", default=0)
    args = parser.parse_args()
    t0 = time.time()
    run_seed(args.seed)
    print(f"A1 FULLBERT SEED {args.seed} DONE in {(time.time()-t0)/60:.1f} min", flush=True)
