# -*- coding: utf-8 -*-
"""C 组诊断（FullBERT 修正版）。

使用修正后的 FullBERT BERT4Rec checkpoint，做：
  C1: 单-mask 情况下 attention 在左侧 / 自身 / 右侧的占比；
  C2: 同一 mask 下对比 bi / causal / future_masked / shuffle 四种前向的
      Cloze 预测指标。

说明：C 组的 mask pairs 仍用 `night_lib.make_cloze_pairs`（单 mask，seed=123），
模型是在标准 BERT4Rec 20% multi-mask 下训练的 FullBERT；这是一个诊断，
不是旧版单-mask baseline。
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))

import night_lib as nl
import bert4rec_full_lib as fb

HERE = Path(__file__).resolve().parent
CKPT = ROOT / "experiments" / "02_attention_direction" / "bert4rec_full_models" / "best_fullbert.pt"
RESULTS_FILE = HERE / "c_fullbert_results.json"


def load_model():
    ckpt = torch.load(CKPT, map_location=nl.DEVICE, weights_only=False)
    cfg = ckpt["cfg"]
    model = fb.FullBERT4Rec(
        nl.NUM_ITEMS, max_len=cfg["max_len"], d_model=cfg["d_model"],
        n_heads=cfg["n_heads"], n_blocks=cfg["n_blocks"],
        dropout=cfg["dropout"], intermediate_size=cfg["intermediate_size"],
        max_position_embeddings=cfg["max_position_embeddings"],
    ).to(nl.DEVICE)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def evaluate_cloze_fullbert(model, histories, pairs, mode="bi", topk=10):
    h_masked, positions, labels = nl.cloze_generate(model, histories, pairs, mode)
    logits = model.logits(h_masked)
    logits[:, 0] = float("-inf")
    logits[:, model.pad] = float("-inf")
    logits[:, model.mask_id] = float("-inf")
    _, topk_idx = torch.topk(logits, topk, dim=1)
    ndcg, rec, mrr = [], [], []
    for i in range(h_masked.size(0)):
        tgt = labels[i]
        pred = topk_idx[i].tolist()
        if tgt in pred:
            rank = pred.index(tgt) + 1
            ndcg.append(1.0 / math.log2(rank + 1))
            rec.append(1.0)
            mrr.append(1.0 / rank)
        else:
            ndcg.append(0.0)
            rec.append(0.0)
            mrr.append(0.0)
    return {"ndcg": float(sum(ndcg) / len(ndcg)),
            "recall": float(sum(rec) / len(rec)),
            "mrr": float(sum(mrr) / len(mrr))}


def main():
    model, ckpt = load_model()
    histories = nl.load_histories(f"{nl.DATA_DIR}/test/input.txt")
    pairs = nl.make_cloze_pairs(histories, model.max_len, n_masks=3, seed=123)
    out = {
        "checkpoint": str(CKPT), "ckpt_best_epoch": ckpt.get("epoch"),
        "ckpt_val_ndcg": ckpt.get("val_ndcg"),
        "n_queries": len(pairs),
    }
    for mode in ["bi", "causal", "future_masked", "shuffle"]:
        t0 = time.time()
        out[f"cloze_{mode}"] = evaluate_cloze_fullbert(model, histories, pairs, mode=mode)
        print(f"  [c] cloze {mode}: {out[f'cloze_{mode}']} ({time.time()-t0:.1f}s)", flush=True)
    t0 = time.time()
    out["attention"] = nl.attention_stats(model, histories, pairs, layers=(0, 1, 2))
    print(f"  [c] attention: {out['attention']} ({time.time()-t0:.1f}s)", flush=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("C FULLBERT DONE", flush=True)


if __name__ == "__main__":
    main()
