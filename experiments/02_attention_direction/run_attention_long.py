# -*- coding: utf-8 -*-
"""更充分训练: BERT4Rec(15% mask) 300 epoch + 三个单-mask 条件 200 epoch。
用于得到更收敛的数字 (不压缩 epoch)。"""
import json, sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))
OUT = Path(__file__).resolve().parent

from bert4rec_lib import (BERT4Rec, BERTTrainDataset, collate_single_mask,
                          collate_15pct_mask, train_epoch_bert, evaluate_bert)

DATA = str(ROOT / "reference" / "gSASRec-pytorch" / "datasets" / "ml1m")
NUM_ITEMS = 3416
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE = dict(d_model=128, n_blocks=2, n_heads=1, dropout=0.5,
            max_len=200, batch_size=64, lr=1e-3)


def train_eval(name, future_mode, mask_type, epochs):
    model = BERT4Rec(NUM_ITEMS, max_len=BASE["max_len"], d_model=BASE["d_model"],
                     n_heads=BASE["n_heads"], n_blocks=BASE["n_blocks"],
                     dropout=BASE["dropout"]).to(DEVICE)
    ds = BERTTrainDataset(f"{DATA}/train/input.txt")
    if mask_type == "single":
        collate = lambda b: collate_single_mask(b, model.pad, model.mask_id, BASE["max_len"], future_mode)
    else:
        collate = lambda b: collate_15pct_mask(b, model.pad, model.mask_id, BASE["max_len"])
    loader = DataLoader(ds, batch_size=BASE["batch_size"], shuffle=True,
                        collate_fn=collate, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=BASE["lr"])
    for ep in range(epochs):
        loss = train_epoch_bert(model, loader, future_mode, opt, DEVICE)
        if (ep + 1) % 50 == 0:
            print(f"  [{name}] ep{ep+1}/{epochs} loss={loss:.4f}", flush=True)
    ndcg, rec, mrr = evaluate_bert(model, f"{DATA}/test/input.txt", f"{DATA}/test/output.txt", DEVICE)
    print(f"  [{name}] NDCG@10={ndcg:.4f} Recall@10={rec:.4f} MRR@10={mrr:.4f}", flush=True)
    return {"ndcg": ndcg, "recall": rec, "mrr": mrr}


if __name__ == "__main__":
    results = {}
    results["bidirectional"] = train_eval("bidirectional", "bi", "single", 200)
    results["causal"] = train_eval("causal", "causal", "single", 200)
    results["shuffle"] = train_eval("shuffle", "shuffle", "single", 200)
    results["bert4rec_15pct"] = train_eval("bert4rec_15pct", "bi", "15pct", 300)
    with open(OUT / "attention_experiment_long.json", "w", encoding="utf-8") as f:
        json.dump({"config": BASE, "results": results}, f, indent=2)
    print("=== 汇总 (更充分训练) ===")
    print(json.dumps(results, indent=2))
    print("DONE")
