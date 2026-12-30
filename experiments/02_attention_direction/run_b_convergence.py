# -*- coding: utf-8 -*-
"""B 组验证集早停（争取训练到收敛）。

模型：
  b1_gsasrec            : gSASRec, k=256, t=0.75
  b2_bert4rec_15pct     : BERT4Rec，标准 15% mask
  b3_bert4rec_single    : BERT4Rec，单 mask
  b4_bert4rec_shuffle   : BERT4Rec，单 mask + shuffle future
  b5_sasrec_softmax     : SASRec，Next-Item + 全目录 softmax

早停：每 25 epoch 在验证集（512 用户）上评估 NDCG@10；连续 4 次没有提升（>1e-4）
则停止；保留最优验证模型，最后在测试集上评估。最大 epoch 数见 MAX_EPOCHS。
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
import gsasrec_lib as gsl

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "b_convergence_models"
RESULTS_FILE = HERE / "b_group_convergence_results.json"
VAL_IN = f"{nl.DATA_DIR}/val/input.txt"
VAL_OUT = f"{nl.DATA_DIR}/val/output.txt"
TEST_IN = f"{nl.DATA_DIR}/test/input.txt"
TEST_OUT = f"{nl.DATA_DIR}/test/output.txt"

SEED = 0
EVAL_EVERY = 25
PATIENCE = 4
MIN_DELTA = 1e-4
MAX_EPOCHS = {
    "b1_gsasrec": 300,
    "b2_bert4rec_15pct": 500,
    "b3_bert4rec_single": 1000,
    "b4_bert4rec_shuffle": 1000,
    "b5_sasrec_softmax": 500,
}


def load_results():
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"config": {"seed": SEED, "eval_every": EVAL_EVERY,
                       "patience": PATIENCE, "min_delta": MIN_DELTA,
                       "max_epochs": MAX_EPOCHS}, "results": {}}


def save_results(res):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = str(RESULTS_FILE) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    Path(tmp).replace(RESULTS_FILE)


def clone_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def load_state(model, state):
    model.load_state_dict({k: v.to(nl.DEVICE) for k, v in state.items()})


def run_bert(name, collate_fn, max_epochs, save_file):
    nl.set_seed(SEED)
    model = bl.BERT4Rec(nl.NUM_ITEMS, max_len=nl.CFG["max_len"], d_model=nl.CFG["d_model"],
                        n_heads=nl.CFG["n_heads"], n_blocks=nl.CFG["n_blocks"],
                        dropout=nl.CFG["dropout"]).to(nl.DEVICE)
    ds = bl.BERTTrainDataset(f"{nl.DATA_DIR}/train/input.txt")
    train_loader = DataLoader(ds, batch_size=nl.CFG["batch_size"], shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=nl.CFG["lr"])
    best_val, best_epoch, best_state = -1.0, 0, None
    stale, stopped = 0, None
    for ep in range(1, max_epochs + 1):
        loss = bl.train_epoch_bert(model, train_loader, "bi", opt, nl.DEVICE)
        if ep % 50 == 0:
            print(f"  [{name}] ep{ep}/{max_epochs} loss={loss:.4f}", flush=True)
        if ep % EVAL_EVERY == 0:
            vn, vr, vm = bl.evaluate_bert(model, VAL_IN, VAL_OUT, nl.DEVICE)
            improved = vn > best_val + MIN_DELTA
            if improved:
                best_val, best_epoch = vn, ep
                best_state = clone_state(model)
                stale = 0
                torch.save({"model": best_state, "epoch": ep, "val_ndcg": vn,
                            "model_type": "bert4rec", "cfg": nl.CFG},
                           save_file)
            else:
                stale += 1
            print(f"  [{name}] ep{ep} val NDCG@10={vn:.4f} best={best_val:.4f}@{best_epoch} stale={stale}", flush=True)
            if stale >= PATIENCE:
                stopped = ep
                break
    stopped = stopped or max_epochs
    load_state(model, best_state)
    tn, tr, tm = bl.evaluate_bert(model, TEST_IN, TEST_OUT, nl.DEVICE)
    return {"ndcg": tn, "recall": tr, "mrr": tm,
            "val_ndcg": best_val, "best_epoch": best_epoch,
            "stopped_epoch": stopped, "max_epochs": max_epochs,
            "stopped_by_early_stop": stopped < max_epochs,
            "epochs": best_epoch, "seed": SEED}


def run_sasrec(name, max_epochs, use_gbce, save_file):
    nl.set_seed(SEED)
    model = gsl.SASRec(nl.NUM_ITEMS, max_len=nl.CFG["max_len"], d_model=nl.CFG["d_model"],
                       n_heads=nl.CFG["n_heads"], n_blocks=nl.CFG["n_blocks"],
                       dropout=nl.CFG["dropout"], tie_emb=False).to(nl.DEVICE)
    if use_gbce:
        k, t = 256, 0.75
        tr, va, te = gsl.build_dataloaders(nl.DATA_DIR, nl.CFG["batch_size"], nl.CFG["max_len"],
                                           k, nl.CFG["eval_batch_size"], nl.NUM_ITEMS)
        opt = torch.optim.Adam(model.parameters(), lr=nl.CFG["lr"])
        step = lambda: gsl.train_epoch(model, tr, nl.NUM_ITEMS, k, t, opt, nl.DEVICE)
        val_eval = lambda: gsl.evaluate(model, va, nl.NUM_ITEMS, nl.DEVICE)
        test_eval = lambda: gsl.evaluate(model, te, nl.NUM_ITEMS, nl.DEVICE)
    else:
        ds = gsl.TrainSeqDataset(f"{nl.DATA_DIR}/train/input.txt", nl.CFG["max_len"] + 1, nl.PAD)
        tr = DataLoader(ds, batch_size=nl.CFG["batch_size"], shuffle=True,
                        collate_fn=lambda b: torch.stack(b), num_workers=0)
        _, va, te = gsl.build_dataloaders(nl.DATA_DIR, nl.CFG["batch_size"], nl.CFG["max_len"],
                                          1, nl.CFG["eval_batch_size"], nl.NUM_ITEMS)
        opt = torch.optim.Adam(model.parameters(), lr=nl.CFG["lr"])
        step = lambda: nl.train_epoch_softmax_sasrec(model, tr, opt, nl.DEVICE)
        val_eval = lambda: gsl.evaluate(model, va, nl.NUM_ITEMS, nl.DEVICE)
        test_eval = lambda: gsl.evaluate(model, te, nl.NUM_ITEMS, nl.DEVICE)

    best_val, best_epoch, best_state = -1.0, 0, None
    stale, stopped = 0, None
    for ep in range(1, max_epochs + 1):
        loss = step()
        if ep % 50 == 0:
            print(f"  [{name}] ep{ep}/{max_epochs} loss={loss:.4f}", flush=True)
        if ep % EVAL_EVERY == 0:
            vn, vr, vm = val_eval()
            improved = vn > best_val + MIN_DELTA
            if improved:
                best_val, best_epoch = vn, ep
                best_state = clone_state(model)
                stale = 0
                torch.save({"model": best_state, "epoch": ep, "val_ndcg": vn,
                            "model_type": "sasrec_gbce" if use_gbce else "sasrec_softmax",
                            "cfg": nl.CFG, "k": (256 if use_gbce else None),
                            "t": (0.75 if use_gbce else None)},
                           save_file)
            else:
                stale += 1
            print(f"  [{name}] ep{ep} val NDCG@10={vn:.4f} best={best_val:.4f}@{best_epoch} stale={stale}", flush=True)
            if stale >= PATIENCE:
                stopped = ep
                break
    stopped = stopped or max_epochs
    load_state(model, best_state)
    tn, tr, tm = test_eval()
    return {"ndcg": tn, "recall": tr, "mrr": tm,
            "val_ndcg": best_val, "best_epoch": best_epoch,
            "stopped_epoch": stopped, "max_epochs": max_epochs,
            "stopped_by_early_stop": stopped < max_epochs,
            "epochs": best_epoch, "seed": SEED}


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    res = load_results()
    R = res["results"]
    t_all = time.time()

    if "b1_gsasrec" not in R:
        t0 = time.time()
        R["b1_gsasrec"] = {**run_sasrec("b1_gsasrec", MAX_EPOCHS["b1_gsasrec"], True,
                                         MODEL_DIR / "b1_gsasrec.pt"),
                           "source": "convergence run", "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [b1] done ({R['b1_gsasrec']['time_min']:.1f} min)", flush=True)

    if "b2_bert4rec_15pct" not in R:
        t0 = time.time()
        collate = lambda b: bl.collate_15pct_mask(b, nl.PAD, nl.MASK_ID, nl.CFG["max_len"])
        R["b2_bert4rec_15pct"] = {**run_bert("b2_bert4rec_15pct", collate,
                                              MAX_EPOCHS["b2_bert4rec_15pct"],
                                              MODEL_DIR / "b2_bert4rec_15pct.pt"),
                                   "source": "convergence run", "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [b2] done ({R['b2_bert4rec_15pct']['time_min']:.1f} min)", flush=True)

    if "b3_bert4rec_single" not in R:
        t0 = time.time()
        collate = lambda b: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID, nl.CFG["max_len"])
        R["b3_bert4rec_single"] = {**run_bert("b3_bert4rec_single", collate,
                                               MAX_EPOCHS["b3_bert4rec_single"],
                                               MODEL_DIR / "b3_bert4rec_single.pt"),
                                    "source": "convergence run", "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [b3] done ({R['b3_bert4rec_single']['time_min']:.1f} min)", flush=True)

    if "b4_bert4rec_shuffle" not in R:
        t0 = time.time()
        collate = lambda b: nl.collate_bert_variant(b, nl.PAD, nl.MASK_ID,
                                                     nl.CFG["max_len"], shuffle_future=True)
        R["b4_bert4rec_shuffle"] = {**run_bert("b4_bert4rec_shuffle", collate,
                                                MAX_EPOCHS["b4_bert4rec_shuffle"],
                                                MODEL_DIR / "b4_bert4rec_shuffle.pt"),
                                     "source": "convergence run", "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [b4] done ({R['b4_bert4rec_shuffle']['time_min']:.1f} min)", flush=True)

    if "b5_sasrec_softmax" not in R:
        t0 = time.time()
        R["b5_sasrec_softmax"] = {**run_sasrec("b5_sasrec_softmax", MAX_EPOCHS["b5_sasrec_softmax"],
                                                False, MODEL_DIR / "b5_sasrec_softmax.pt"),
                                   "source": "convergence run", "time_min": (time.time() - t0) / 60}
        save_results(res)
        print(f"  [b5] done ({R['b5_sasrec_softmax']['time_min']:.1f} min)", flush=True)

    print(f"B-CONVERGENCE DONE in {(time.time() - t_all) / 60:.1f} min", flush=True)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
