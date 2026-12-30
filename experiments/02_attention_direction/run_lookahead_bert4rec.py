# -*- coding: utf-8 -*-
"""Lookahead-K BERT4Rec 实验（标准 15% mask Cloze + banded future attention）。

K 的含义：每个 query 最多能看到右侧 K 个未来位置。
- K=0 等价于因果注意力
- K=1 为 Lookahead-1
- K=None（K=∞）为完整双向 BERT4Rec，复现 B2 的 200 epoch 结果作为参考

设置：标准 BERT4Rec 15% mask，200 epoch，seed=0；训练和推理使用同一 lookahead 掩码。
用法（项目根目录）:
    python experiments/02_attention_direction/run_lookahead_bert4rec.py
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))

import night_lib as nl
import bert4rec_lib as bl

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "lookahead_models"
RESULTS_FILE = HERE / "lookahead_bert4rec_results.json"
B_RESULTS_FILE = HERE / "b_group_200ep_results.json"
EPOCHS = 200
SEED = 0
K_VALUES = [0, 1, 2, 3, 5, 8]


def load_results():
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"config": {"epochs": EPOCHS, "seed": SEED, "mask": "15pct",
                       "model_cfg": nl.CFG}, "results": {}}


def save_results(res):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = str(RESULTS_FILE) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    Path(tmp).replace(RESULTS_FILE)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    res = load_results()
    R = res["results"]
    t_all = time.time()

    for K in K_VALUES:
        key = f"k_{K}"
        if key in R:
            continue
        t0 = time.time()
        collate = lambda b: bl.collate_15pct_mask(b, nl.PAD, nl.MASK_ID, nl.CFG["max_len"])
        model, m = nl.train_eval_bert_variant(
            f"lookahead_{K}", collate, EPOCHS, future_mode="bi", seed=SEED,
            save_path=str(MODEL_DIR / f"lookahead_{K}.pt"), log_every=50,
            lookahead=K)
        R[key] = {**m, "K": K, "epochs": EPOCHS, "seed": SEED,
                  "lookahead": K, "source": "new run",
                  "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [lookahead {K}] saved ({R[key]['time_min']:.1f} min)", flush=True)

    # K=∞: 复用 B 组 200 epoch 的 BERT4Rec-15% 结果
    if "k_inf" not in R and B_RESULTS_FILE.exists():
        with open(B_RESULTS_FILE, encoding="utf-8") as f:
            b = json.load(f)
        b2 = b.get("results", {}).get("b2_bert4rec_15pct")
        if b2 is not None:
            R["k_inf"] = {**{k: b2[k] for k in ("ndcg", "recall", "mrr")},
                          "K": None, "epochs": b2.get("epochs", EPOCHS),
                          "seed": b2.get("seed", SEED), "lookahead": None,
                          "source": "reused from B2 (full bidirectional, 200 epoch)"}
            save_results(res)
            print("  [lookahead inf] reused B2", flush=True)

    print(f"LOOKAHEAD DONE in {(time.time() - t_all) / 60:.1f} min", flush=True)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
