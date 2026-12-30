# -*- coding: utf-8 -*-
"""Steam 数据集上的泛化实验 (优先级 2 的"泛化"部分)。

与 ML-1M 相同: 三个单-mask 条件 (bidirectional / causal / shuffle), 100 epoch。
数据为子采样 Steam (40000 用户 / 6265 item)。
"""
import json, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))
OUT = Path(__file__).resolve().parent

from bert4rec_lib import (BERT4Rec, BERTTrainDataset, collate_single_mask,
                          train_epoch_bert, evaluate_bert)

DATA = str(ROOT / "reference" / "gSASRec-pytorch" / "datasets" / "steam")
NUM_ITEMS = 6265
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE = dict(d_model=128, n_blocks=2, n_heads=1, dropout=0.5,
            max_len=200, batch_size=128, lr=1e-3, epochs=250)


def train_eval(name, future_mode):
    model = BERT4Rec(NUM_ITEMS, max_len=BASE["max_len"], d_model=BASE["d_model"],
                     n_heads=BASE["n_heads"], n_blocks=BASE["n_blocks"],
                     dropout=BASE["dropout"]).to(DEVICE)
    ds = BERTTrainDataset(f"{DATA}/train/input.txt")
    collate = lambda b: collate_single_mask(b, model.pad, model.mask_id, BASE["max_len"], future_mode)
    loader = DataLoader(ds, batch_size=BASE["batch_size"], shuffle=True,
                        collate_fn=collate, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=BASE["lr"])
    for ep in range(BASE["epochs"]):
        loss = train_epoch_bert(model, loader, future_mode, opt, DEVICE)
        if (ep + 1) % 25 == 0:
            print(f"  [{name}] ep{ep+1}/{BASE['epochs']} loss={loss:.4f}", flush=True)
    ndcg, rec, mrr = evaluate_bert(model, f"{DATA}/test/input.txt", f"{DATA}/test/output.txt", DEVICE)
    print(f"  [{name}] NDCG@10={ndcg:.4f} Recall@10={rec:.4f} MRR@10={mrr:.4f}", flush=True)
    return {"ndcg": ndcg, "recall": rec, "mrr": mrr}


if __name__ == "__main__":
    results = {}
    results["bidirectional"] = train_eval("bidirectional", "bi")
    results["causal"] = train_eval("causal", "causal")
    results["shuffle"] = train_eval("shuffle", "shuffle")
    with open(OUT / "steam_generalization_results.json", "w", encoding="utf-8") as f:
        json.dump({"config": BASE, "dataset": "steam_sub40k", "results": results}, f, indent=2)
    print("=== Steam 汇总 ===")
    print(json.dumps(results, indent=2))
    print("DONE")
