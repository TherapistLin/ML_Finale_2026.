# -*- coding: utf-8 -*-
"""夜间挂机实验入口 (可断点续跑, 结果增量写入 night_results.json)。

用法:
    python run_night_experiments.py [all|baseline|diag|a1|c3|c4|shuffle|softmax|sampling]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lib"))
NIGHT_DIR = Path(__file__).resolve().parent

import night_lib as nl
import gsasrec_lib as gsl

RESULTS_FILE = str(NIGHT_DIR / "night_results.json")
MODEL_DIR = str(NIGHT_DIR / "night_models")
SEED = 0
BERT_EPOCHS = 200
GBCE_EPOCHS = 80
K = 64
T_LIST = [0.75, 0.0]
COOC_CACHE = str(NIGHT_DIR / "night_cooc_w5.npy")


def load_results():
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_results(res):
    tmp = RESULTS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    os.replace(tmp, RESULTS_FILE)


def load_bert_model(name):
    model = nl.bl.BERT4Rec(nl.NUM_ITEMS, max_len=nl.CFG["max_len"], d_model=nl.CFG["d_model"],
                           n_heads=nl.CFG["n_heads"], n_blocks=nl.CFG["n_blocks"],
                           dropout=nl.CFG["dropout"]).to(nl.DEVICE)
    ckpt = torch.load(os.path.join(MODEL_DIR, name + ".pt"), map_location=nl.DEVICE,
                      weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


# ------------------------------------------------------------
def ensure_baseline(res):
    key = "bert_single_bi"
    path = os.path.join(MODEL_DIR, "bert_single_bi.pt")
    if key in res and os.path.exists(path):
        return
    model, m = nl.train_eval_bert_variant(
        key,
        lambda b: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID, nl.CFG["max_len"]),
        BERT_EPOCHS, future_mode="bi", seed=SEED, save_path=path, log_every=50)
    res[key] = {**m, "epochs": BERT_EPOCHS, "seed": SEED,
                "future_mode": "bi", "mask": "single", "note": "baseline bidirectional single-mask Cloze"}
    save_results(res)


def run_diagnostics(res):
    if "diag" in res:
        return
    model = load_bert_model("bert_single_bi")
    histories = nl.load_histories(f"{nl.DATA_DIR}/test/input.txt")
    pairs = nl.make_cloze_pairs(histories, nl.CFG["max_len"], n_masks=3, seed=123)
    diag = {"n_queries": len(pairs)}
    for mode in ["bi", "causal", "future_masked", "shuffle"]:
        t0 = time.time()
        diag[f"cloze_{mode}"] = nl.evaluate_cloze(model, histories, pairs, mode=mode)
        print(f"  [diag] cloze {mode}: {diag[f'cloze_{mode}']} ({time.time()-t0:.1f}s)", flush=True)
        save_results({**res, "diag": diag})
    t0 = time.time()
    attn = nl.attention_stats(model, histories, pairs, layers=(0, 1))
    diag["attention"] = attn
    print(f"  [diag] attention: {attn} ({time.time()-t0:.1f}s)", flush=True)
    # attention of shuffle-trained model, if available
    shuffle_path = os.path.join(MODEL_DIR, "bert_single_bi_shuffle.pt")
    if os.path.exists(shuffle_path):
        smodel = load_bert_model("bert_single_bi_shuffle")
        diag["attention_shuffle_model"] = nl.attention_stats(
            smodel, histories, pairs, layers=(0, 1))
    res["diag"] = diag
    save_results(res)


def run_a1(res):
    for M in [0, 1, 2, 3, 5, 8]:
        key = f"a1_window_{M}"
        if key in res:
            continue
        model, m = nl.train_eval_bert_variant(
            key,
            lambda b, M=M: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID,
                                                   nl.CFG["max_len"], window=M),
            BERT_EPOCHS, future_mode="bi", seed=SEED, log_every=50)
        res[key] = {**m, "M": M, "epochs": BERT_EPOCHS, "seed": SEED,
                    "future_mode": "bi", "mask": "single"}
        save_results(res)


def run_c3(res):
    for p in [0.25, 0.5, 0.75, 1.0]:
        key = f"c3_p_last_{p}"
        if key in res:
            continue
        model, m = nl.train_eval_bert_variant(
            key,
            lambda b, p=p: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID,
                                                   nl.CFG["max_len"], p_last=p),
            BERT_EPOCHS, future_mode="bi", seed=SEED, log_every=50)
        res[key] = {**m, "p_last": p, "epochs": BERT_EPOCHS, "seed": SEED,
                    "future_mode": "bi", "mask": "single"}
        save_results(res)


def run_c4(res):
    for p in [0.25, 0.5, 0.75]:
        key = f"c4_drop_{p}"
        if key in res:
            continue
        model, m = nl.train_eval_bert_variant(
            key,
            lambda b, p=p: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID,
                                                   nl.CFG["max_len"], drop_future_prob=p),
            BERT_EPOCHS, future_mode="bi", seed=SEED, log_every=50)
        res[key] = {**m, "drop_future_prob": p, "epochs": BERT_EPOCHS, "seed": SEED,
                    "future_mode": "bi", "mask": "single"}
        save_results(res)


def run_shuffle(res):
    key = "bert_single_bi_shuffle"
    if key in res and os.path.exists(os.path.join(MODEL_DIR, key + ".pt")):
        return
    model, m = nl.train_eval_bert_variant(
        key,
        lambda b: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID,
                                          nl.CFG["max_len"], shuffle_future=True),
        BERT_EPOCHS, future_mode="bi", seed=SEED, log_every=50,
        save_path=os.path.join(MODEL_DIR, key + ".pt"))
    res[key] = {**m, "epochs": BERT_EPOCHS, "seed": SEED,
                "future_mode": "bi", "mask": "single", "shuffle_future": True}
    save_results(res)


def run_softmax(res):
    key = "sasrec_softmax"
    if key in res:
        return
    model, m = nl.train_eval_sasrec_softmax(epochs=GBCE_EPOCHS, seed=SEED, log_every=5,
                                            name=key)
    res[key] = {**m, "epochs": GBCE_EPOCHS, "seed": SEED,
                "loss": "full_softmax", "train": "next_item", "test": "next_item"}
    save_results(res)


def run_sampling(res):
    if os.path.exists(COOC_CACHE):
        C = np.load(COOC_CACHE)
    else:
        C = nl.build_cooccurrence(f"{nl.DATA_DIR}/train/input.txt", nl.NUM_ITEMS, 5)
        np.save(COOC_CACHE, C)
    uniform = nl.UniformSampler(device=nl.DEVICE)
    cooc = nl.CooccurrenceSampler(C, eps=0.1, device=nl.DEVICE)
    reject = nl.RejectionSampler(C, threshold=5, device=nl.DEVICE)
    for t in T_LIST:
        for kind, sampler in [("uniform", uniform), ("cooc", cooc), ("reject", reject)]:
            key = f"sampling_{kind}_k{K}_t{t}"
            if key in res:
                continue
            model, m = nl.train_eval_gbce_sampled(key, sampler, K, t, GBCE_EPOCHS,
                                                  seed=SEED, log_every=20)
            res[key] = {**m, "k": K, "t": t, "epochs": GBCE_EPOCHS, "seed": SEED,
                        "beta": nl.beta_from_t(t, K), "sampler": kind,
                        "window": 5, "eps": (0.1 if kind == "cooc" else None),
                        "reject_threshold": (5 if kind == "reject" else None)}
            save_results(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phases", nargs="*", default=["all"])
    args = ap.parse_args()
    phases = args.phases
    if phases == ["all"]:
        phases = ["baseline", "diag", "a1", "c3", "c4", "shuffle", "softmax", "sampling"]
    res = load_results()
    t0 = time.time()
    print(f"device={nl.DEVICE} seed={SEED} phases={phases}", flush=True)
    if "baseline" in phases:
        ensure_baseline(res)
    if "diag" in phases:
        run_diagnostics(res)
    if "a1" in phases:
        run_a1(res)
    if "c3" in phases:
        run_c3(res)
    if "c4" in phases:
        run_c4(res)
    if "shuffle" in phases:
        run_shuffle(res)
    if "softmax" in phases:
        run_softmax(res)
    if "sampling" in phases:
        run_sampling(res)
    print(f"ALL DONE in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
