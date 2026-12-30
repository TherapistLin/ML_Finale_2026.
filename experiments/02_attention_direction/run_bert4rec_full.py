# -*- coding: utf-8 -*-
"""按 gSASRec 官方 FullBERT 配置重跑 BERT4Rec-15%/20% 基线。

背景：
  原 `BERT4Rec` 使用 `TransformerBlock`（Pre-LN、ReLU、1x FFN、dropout=0.5、
  1 head、2 layers），与 gSASRec 官方代码里的 BERT4Rec baseline 不一致。
  官方 baseline 使用 HuggingFace BERT（FullBERT）：
    hidden_size=128, intermediate_size=128, n_heads=2, n_layers=3,
    dropout=0.2, gelu, max_position_embeddings=400, type_vocab_size=2,
    mask_prob=0.2, max_predictions_per_seq=20, 左 padding, MLM head。
  本脚本用 `lib/bert4rec_full_lib.py` 的 PyTorch 等价实现训练。

训练设置（对齐官方 common_benchmark_config）：
  batch_size=64, max_batches_per_epoch=64, Adam lr=1e-3,
  max_epochs=10000, early_stop_epochs=200（验证 NDCG@10 无提升 200 epoch 早停）。
  验证集仍使用本项目数据划分的 512 用户；每 5 epoch 评估一次验证集。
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
MODEL_DIR = HERE / "bert4rec_full_models"
RESULTS_FILE = HERE / "bert4rec_full_results.json"
VAL_IN = f"{nl.DATA_DIR}/val/input.txt"
VAL_OUT = f"{nl.DATA_DIR}/val/output.txt"
TEST_IN = f"{nl.DATA_DIR}/test/input.txt"
TEST_OUT = f"{nl.DATA_DIR}/test/output.txt"

SEED = 0
CFG = {
    "max_len": 200,
    "d_model": 128,
    "n_heads": 2,
    "n_blocks": 3,
    "dropout": 0.2,
    "intermediate_size": 128,
    "max_position_embeddings": 400,
    "mask_ratio": 0.2,
    "max_predictions_per_seq": 20,
    "batch_size": 64,
    "max_batches_per_epoch": 64,
    "lr": 1e-3,
    "max_epochs": 10000,
    "early_stop_epochs": 200,
    "eval_every": 5,
    "min_delta": 1e-4,
    "eval_batch_size": 256,
}


def save_state(path, model, epoch, val_ndcg):
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"model": state, "epoch": epoch, "val_ndcg": val_ndcg,
                "cfg": CFG, "seed": SEED}, path)


def load_results():
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"config": {**CFG, "seed": SEED}, "status": "running"}


def save_results(res):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = str(RESULTS_FILE) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    Path(tmp).replace(RESULTS_FILE)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()
    results["status"] = "running"
    results["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_results(results)

    nl.set_seed(SEED)
    model = fb.FullBERT4Rec(
        nl.NUM_ITEMS, max_len=CFG["max_len"], d_model=CFG["d_model"],
        n_heads=CFG["n_heads"], n_blocks=CFG["n_blocks"],
        dropout=CFG["dropout"], intermediate_size=CFG["intermediate_size"],
        max_position_embeddings=CFG["max_position_embeddings"],
    ).to(nl.DEVICE)
    ds = bl.BERTTrainDataset(f"{nl.DATA_DIR}/train/input.txt")
    train_loader = DataLoader(
        ds, batch_size=CFG["batch_size"], shuffle=True, num_workers=0,
        collate_fn=lambda b: fb.collate_fullbert_mask(
            b, nl.PAD, nl.MASK_ID, CFG["max_len"],
            mask_ratio=CFG["mask_ratio"],
            max_predictions_per_seq=CFG["max_predictions_per_seq"]),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"])

    best_val, best_epoch, best_state = -1.0, 0, None
    stale = 0
    stopped_epoch = CFG["max_epochs"]
    for ep in range(1, CFG["max_epochs"] + 1):
        model.train()
        total, n = 0.0, 0
        for bi, (padded, mask_pos, mask_label) in enumerate(train_loader):
            if bi >= CFG["max_batches_per_epoch"]:
                break
            padded = padded.to(nl.DEVICE)
            mask_pos = mask_pos.to(nl.DEVICE)
            mask_label = mask_label.to(nl.DEVICE)
            h = model(padded)
            loss = fb.fullbert_loss(model, h, mask_pos, mask_label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * padded.size(0)
            n += padded.size(0)
        train_loss = total / max(n, 1)
        if ep % 50 == 0:
            print(f"  [fullbert] ep{ep}/{CFG['max_epochs']} train_loss={train_loss:.4f}", flush=True)

        if ep % CFG["eval_every"] == 0:
            vn, vr, vm = fb.evaluate_fullbert(
                model, VAL_IN, VAL_OUT, nl.DEVICE, batch_size=CFG["eval_batch_size"])
            improved = vn > best_val + CFG["min_delta"]
            if improved:
                best_val, best_epoch = vn, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
                save_state(MODEL_DIR / "best_fullbert.pt", model, ep, vn)
            else:
                stale += 1
            if ep % 25 == 0 or improved:
                print(f"  [fullbert] ep{ep} val NDCG@10={vn:.4f} best={best_val:.4f}@{best_epoch} stale={stale}", flush=True)
            results.update({
                "best_val_ndcg": best_val, "best_epoch": best_epoch,
                "last_val_ndcg": vn, "stopped_epoch": ep,
                "train_loss": train_loss, "status": "running",
            })
            save_results(results)
            if ep - best_epoch >= CFG["early_stop_epochs"]:
                stopped_epoch = ep
                print(f"  [fullbert] early stop at epoch {ep}, best epoch {best_epoch}", flush=True)
                break
        else:
            stopped_epoch = ep
    else:
        stopped_epoch = CFG["max_epochs"]

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(nl.DEVICE) for k, v in best_state.items()})
    tn, tr, tm = fb.evaluate_fullbert(
        model, TEST_IN, TEST_OUT, nl.DEVICE, batch_size=CFG["eval_batch_size"])
    results.update({
        "ndcg": tn, "recall": tr, "mrr": tm,
        "best_val_ndcg": best_val, "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch, "status": "completed",
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stopped_by_early_stop": stopped_epoch < CFG["max_epochs"],
    })
    save_results(results)
    print("FULLBERT DONE", flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
