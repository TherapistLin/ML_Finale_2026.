# -*- coding: utf-8 -*-
"""【已弃用 / 仅保留历史】100 epoch 早期版单向 vs 双向注意力对照实验。

! 正式结果请使用上层目录的 run_attention_long.py (200/300 epoch)。
! 本脚本生成的 100 epoch 结果 attention_experiment_results.json 已删除。

三个条件 (单 mask, 保证"未来"定义清晰):
  - bidirectional : 双向注意力 (标准 BERT4Rec)
  - causal        : 因果注意力 (真·单向)
  - shuffle       : 双向注意力, 但 mask 之后的输入随机打乱 (未来内容保留、顺序丢失)
另加:
  - bert15        : 标准 BERT4Rec (15% 随机 mask, 双向), 用于论文对比
"""
import json, sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "lib"))
OUT = Path(__file__).resolve().parent

from bert4rec_lib import (BERT4Rec, BERTTrainDataset, collate_single_mask,
                          collate_15pct_mask, train_epoch_bert, evaluate_bert)

DATA = str(ROOT / "reference" / "gSASRec-pytorch" / "datasets" / "ml1m")
NUM_ITEMS = 3416
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CFG = dict(d_model=128, n_blocks=2, n_heads=1, dropout=0.5,
           max_len=200, batch_size=64, lr=1e-3, epochs=100)

print(f"device={DEVICE} cfg={CFG}", flush=True)


def train_eval(name, future_mode, mask_type="single"):
    model = BERT4Rec(NUM_ITEMS, max_len=CFG["max_len"], d_model=CFG["d_model"],
                     n_heads=CFG["n_heads"], n_blocks=CFG["n_blocks"],
                     dropout=CFG["dropout"]).to(DEVICE)
    ds = BERTTrainDataset(f"{DATA}/train/input.txt")
    if mask_type == "single":
        collate = lambda b: collate_single_mask(b, model.pad, model.mask_id, CFG["max_len"], future_mode)
    else:
        collate = lambda b: collate_15pct_mask(b, model.pad, model.mask_id, CFG["max_len"])
    loader = DataLoader(ds, batch_size=CFG["batch_size"], shuffle=True,
                        collate_fn=collate, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    for ep in range(CFG["epochs"]):
        t0 = time.time()
        loss = train_epoch_bert(model, loader, future_mode, opt, DEVICE)
        if (ep + 1) % 20 == 0:
            print(f"  [{name}] ep{ep+1}/{CFG['epochs']} loss={loss:.4f} ({time.time()-t0:.1f}s)", flush=True)
    ndcg, rec, mrr = evaluate_bert(model, f"{DATA}/test/input.txt", f"{DATA}/test/output.txt", DEVICE)
    print(f"  [{name}] NDCG@10={ndcg:.4f} Recall@10={rec:.4f} MRR@10={mrr:.4f}", flush=True)
    return {"ndcg": ndcg, "recall": rec, "mrr": mrr}


if __name__ == "__main__":
    results = {}
    results["bidirectional"] = train_eval("bidirectional", "bi", "single")
    results["causal"] = train_eval("causal", "causal", "single")
    results["shuffle"] = train_eval("shuffle", "shuffle", "single")
    results["bert4rec_15pct"] = train_eval("bert4rec_15pct", "bi", "15pct")
    with open(OUT / "attention_experiment_100ep_legacy.json", "w", encoding="utf-8") as f:
        json.dump({"config": CFG, "results": results}, f, indent=2)
    print("=== 汇总 ===")
    print(json.dumps(results, indent=2))
    print("DONE")
