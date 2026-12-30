# -*- coding: utf-8 -*-
"""B 组统一 200 epoch 的核心对照实验（seed=0）。

包含：
  B1 gSASRec          : 单向 Next-Item + gBCE(k=256, t=0.75)
  B2 BERT4Rec-15%     : 双向 Cloze(15% mask) + softmax
  B3 BERT4Rec-single  : 双向 Cloze(单 mask) + softmax（复用 A 组 seed=0 的 200 epoch 结果）
  B4 BERT4Rec-shuffle : 双向 Cloze(单 mask) + 打乱 mask 右侧 + softmax
  B5 SASRec-softmax   : 单向 Next-Item + 全目录 softmax（无负采样；论文关键控制）

用法（项目根目录）:
    python experiments/02_attention_direction/run_b_group_200ep.py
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
MODEL_DIR = HERE / "b_group_models"
RESULTS_FILE = HERE / "b_group_200ep_results.json"
EPOCHS = 200
SEED = 0
K = 256
T = 0.75
NIGHT_RESULTS = ROOT / "experiments" / "03_future_and_sampling" / "night_results.json"
NIGHT_BASELINE_MODEL = ROOT / "experiments" / "03_future_and_sampling" / "night_models" / "bert_single_bi.pt"


def load_results():
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"config": {"epochs": EPOCHS, "seed": SEED, "k": K, "t": T,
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

    # ---------- B1 gSASRec (200 epoch, seed=0) ----------
    if "b1_gsasrec" not in R:
        t0 = time.time()
        sampler = nl.UniformSampler(device=nl.DEVICE)
        model, m = nl.train_eval_gbce_sampled(
            "b1_gsasrec_200ep", sampler, K, T, EPOCHS, seed=SEED, log_every=50)
        torch.save({"model": model.state_dict(), "model_cfg": nl.CFG,
                    "k": K, "t": T, "epochs": EPOCHS, "seed": SEED},
                   MODEL_DIR / "b1_gsasrec.pt")
        R["b1_gsasrec"] = {**m, "epochs": EPOCHS, "seed": SEED, "k": K, "t": T,
                           "source": "new run", "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [B1] saved ({R['b1_gsasrec']['time_min']:.1f} min)", flush=True)

    # ---------- B2 BERT4Rec 15% mask (200 epoch, seed=0) ----------
    if "b2_bert4rec_15pct" not in R:
        t0 = time.time()
        collate = lambda b: bl.collate_15pct_mask(b, nl.PAD, nl.MASK_ID, nl.CFG["max_len"])
        model, m = nl.train_eval_bert_variant(
            "b2_bert4rec_15pct_200ep", collate, EPOCHS, future_mode="bi",
            seed=SEED, save_path=str(MODEL_DIR / "b2_bert4rec_15pct.pt"), log_every=50)
        R["b2_bert4rec_15pct"] = {**m, "epochs": EPOCHS, "seed": SEED,
                                   "source": "new run", "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [B2] saved ({R['b2_bert4rec_15pct']['time_min']:.1f} min)", flush=True)

    # ---------- B3 BERT4Rec single-mask (reuse A-group seed=0, 200 epoch) ----------
    if "b3_bert4rec_single" not in R:
        if NIGHT_RESULTS.exists():
            with open(NIGHT_RESULTS, encoding="utf-8") as f:
                nr = json.load(f)
            base = nr.get("bert_single_bi")
        else:
            base = None
        if base is not None and NIGHT_BASELINE_MODEL.exists():
            R["b3_bert4rec_single"] = {
                **{k: base[k] for k in ("ndcg", "recall", "mrr")},
                "epochs": base.get("epochs", EPOCHS), "seed": base.get("seed", SEED),
                "source": "reused from A-group baseline (seed=0, 200 epoch)",
                "model": str(NIGHT_BASELINE_MODEL.relative_to(ROOT)),
            }
            save_results(res)
            print("  [B3] reused A-group baseline", flush=True)
        else:
            # fallback: train it
            t0 = time.time()
            collate = lambda b: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID, nl.CFG["max_len"])
            model, m = nl.train_eval_bert_variant(
                "b3_bert4rec_single_200ep", collate, EPOCHS, future_mode="bi",
                seed=SEED, save_path=str(MODEL_DIR / "b3_bert4rec_single.pt"), log_every=50)
            R["b3_bert4rec_single"] = {**m, "epochs": EPOCHS, "seed": SEED,
                                       "source": "new run (fallback)", "time_min": (time.time() - t0) / 60}
            save_results(res)
            print("  [B3] trained fallback baseline", flush=True)

    # ---------- B4 BERT4Rec shuffle (200 epoch, seed=0) ----------
    if "b4_bert4rec_shuffle" not in R:
        t0 = time.time()
        collate = lambda b: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID,
                                                     nl.CFG["max_len"], shuffle_future=True)
        model, m = nl.train_eval_bert_variant(
            "b4_bert4rec_shuffle_200ep", collate, EPOCHS, future_mode="bi",
            seed=SEED, save_path=str(MODEL_DIR / "b4_bert4rec_shuffle.pt"), log_every=50)
        R["b4_bert4rec_shuffle"] = {**m, "epochs": EPOCHS, "seed": SEED,
                                     "source": "new run", "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [B4] saved ({R['b4_bert4rec_shuffle']['time_min']:.1f} min)", flush=True)

    # ---------- B5 SASRec-softmax (单向 Next-Item + 全目录 softmax, 200 epoch, seed=0) ----------
    if "b5_sasrec_softmax" not in R:
        t0 = time.time()
        model, m = nl.train_eval_sasrec_softmax(
            epochs=EPOCHS, seed=SEED, log_every=10, name="b5_sasrec_softmax_200ep")
        torch.save({"model": model.state_dict(), "model_cfg": nl.CFG,
                    "epochs": EPOCHS, "seed": SEED},
                   MODEL_DIR / "b5_sasrec_softmax.pt")
        R["b5_sasrec_softmax"] = {**m, "epochs": EPOCHS, "seed": SEED,
                                   "loss": "full_softmax", "train": "next_item",
                                   "test": "next_item", "source": "new run",
                                   "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [B5] saved ({R['b5_sasrec_softmax']['time_min']:.1f} min)", flush=True)

    print(f"B-GROUP DONE in {(time.time() - t_all) / 60:.1f} min", flush=True)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
