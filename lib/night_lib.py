# -*- coding: utf-8 -*-
"""夜间实验工具库 (优先级2: 未来信息、负采样、H1/H2 诊断)。

约定协议 (按用户确认):
  - 单向注意力模型: 训练任务 = Next-Item (序列左移), 测试 = Next-Item。
  - 双向注意力模型: 训练任务 = Cloze, 测试 = Next-Item。
"""

import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import gsasrec_lib as gsl
import bert4rec_lib as bl

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = str(ROOT / "reference" / "gSASRec-pytorch" / "datasets" / "ml1m")
NUM_ITEMS = 3416
PAD = NUM_ITEMS + 1
MASK_ID = NUM_ITEMS + 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CFG = dict(d_model=128, n_heads=1, n_blocks=2, dropout=0.5, max_len=200,
           batch_size=64, lr=1e-3, eval_batch_size=256)


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_histories(path):
    with open(path, encoding="utf-8") as f:
        return [list(map(int, l.split())) for l in f if l.strip()]


# ============================================================
# 1. BERT4Rec 变体: collate + 训练
# ============================================================

def _left_pad(batch, pad, max_len):
    B = len(batch)
    lengths = [min(len(s), max_len) for s in batch]
    x = torch.full((B, max_len), pad, dtype=torch.long)
    for i, s in enumerate(batch):
        n = lengths[i]
        x[i, max_len - n:] = s[-n:]
    return x, lengths


def collate_bert_variant(batch, pad, mask_id, max_len, window=None,
                         p_last=0.0, drop_future_prob=0.0, shuffle_future=False):
    """通用单-mask Cloze collate。

    window: 只保留 mask 右侧最近 window 个 item (None=不截断)。
    p_last : 以概率 p_last 选择最后一个有效位置作为 mask (p_last=1 => 只 mask 末位)。
    drop_future_prob: 以概率整段丢弃 mask 右侧的输入。
    shuffle_future: 是否打乱 mask 右侧的输入 (保留内容、丢失顺序)。
    """
    x, lengths = _left_pad(batch, pad, max_len)
    B = x.size(0)
    mask_pos = torch.zeros(B, 1, dtype=torch.long)
    mask_label = torch.zeros(B, 1, dtype=torch.long)
    for i in range(B):
        n = lengths[i]
        start = max_len - n
        if p_last > 0.0 and np.random.rand() < p_last:
            k = n - 1
        elif n >= 3:
            k = int(np.random.randint(1, n - 1))
        else:
            k = 0
        p = start + k
        mask_label[i, 0] = x[i, p]
        x[i, p] = mask_id
        mask_pos[i, 0] = p

        if window is not None:
            end = p + int(window) + 1
            if end < max_len:
                x[i, end:] = pad
        if shuffle_future and p + 1 < max_len:
            fut = x[i, p + 1:].clone()
            perm = torch.randperm(fut.numel())
            x[i, p + 1:] = fut[perm]
        if drop_future_prob > 0.0 and np.random.rand() < drop_future_prob:
            x[i, p + 1:] = pad
    return x, mask_pos, mask_label


def train_eval_bert_variant(name, collate_fn, epochs, future_mode="bi",
                            seed=0, save_path=None, log_every=50, lookahead=None):
    set_seed(seed)
    model = bl.BERT4Rec(NUM_ITEMS, max_len=CFG["max_len"], d_model=CFG["d_model"],
                        n_heads=CFG["n_heads"], n_blocks=CFG["n_blocks"],
                        dropout=CFG["dropout"]).to(DEVICE)
    ds = bl.BERTTrainDataset(f"{DATA_DIR}/train/input.txt")
    loader = DataLoader(ds, batch_size=CFG["batch_size"], shuffle=True,
                        collate_fn=collate_fn, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    for ep in range(epochs):
        t0 = time.time()
        loss = bl.train_epoch_bert(model, loader, future_mode, opt, DEVICE, lookahead=lookahead)
        if (ep + 1) % log_every == 0:
            print(f"  [{name}] ep{ep+1}/{epochs} loss={loss:.4f} ({time.time()-t0:.2f}s)", flush=True)
    ndcg, rec, mrr = bl.evaluate_bert(model, f"{DATA_DIR}/test/input.txt",
                                      f"{DATA_DIR}/test/output.txt", DEVICE, lookahead=lookahead)
    print(f"  [{name}] NDCG@10={ndcg:.4f} Recall@10={rec:.4f} MRR@10={mrr:.4f}", flush=True)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({"model": model.state_dict(), "cfg": CFG, "lookahead": lookahead}, save_path)
    return model, {"ndcg": ndcg, "recall": rec, "mrr": mrr}


# ============================================================
# 2. Cloze 诊断: 用同一批 mask, 对比 未来可见 / 未来被删 / 未来打乱 / 因果
# ============================================================

def make_cloze_pairs(histories, max_len, n_masks=1, seed=0):
    rng = np.random.default_rng(seed)
    pairs = []
    for hi, hh in enumerate(histories):
        hh = hh[-max_len:]
        n = len(hh)
        start = max_len - n
        if n >= 3:
            mid = np.arange(1, n - 1)
            if n_masks <= len(mid):
                ks = rng.choice(mid, size=n_masks, replace=False)
            else:
                ks = rng.choice(mid, size=n_masks, replace=True)
        else:
            ks = np.zeros(n_masks, dtype=int)
        for k in ks:
            pairs.append((hi, start, int(start + k)))
    return pairs


def cloze_generate(model, histories, pairs, mode, batch_size=256):
    """对给定 pairs 生成 masked 输入并前向, 返回 (h_masked, positions, labels)。"""
    max_len = model.max_len
    H = len(pairs)
    hs = []
    positions = []
    labels = []
    for b in range(0, H, batch_size):
        chunk = pairs[b:b + batch_size]
        B = len(chunk)
        x = torch.full((B, max_len), model.pad, dtype=torch.long)
        pos_b = []
        lbl_b = []
        for i, (hi, start, p) in enumerate(chunk):
            hh = histories[hi][-max_len:]
            x[i, start:] = torch.tensor(hh, dtype=torch.long)
            lbl_b.append(int(x[i, p].item()))
            x[i, p] = model.mask_id
            pos_b.append(p)
        x = x.to(DEVICE)
        if mode == "future_masked":
            for i, p in enumerate(pos_b):
                x[i, p + 1:] = model.pad
        elif mode == "shuffle":
            for i, p in enumerate(pos_b):
                if p + 1 < max_len:
                    fut = x[i, p + 1:].clone()
                    x[i, p + 1:] = fut[torch.randperm(fut.numel())]
        causal = (mode == "causal")
        h = model(x, causal=causal)
        idx = torch.arange(B, device=DEVICE)
        pos_t = torch.tensor(pos_b, device=DEVICE)
        hs.append(h[idx, pos_t])
        positions.extend(pos_b)
        labels.extend(lbl_b)
    return torch.cat(hs, dim=0), positions, labels


@torch.no_grad()
def evaluate_cloze(model, histories, pairs, mode="bi", topk=10):
    model.eval()
    h_masked, positions, labels = cloze_generate(model, histories, pairs, mode)
    logits = h_masked @ model.item_emb.weight.T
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
    return {"ndcg": float(np.mean(ndcg)), "recall": float(np.mean(rec)),
            "mrr": float(np.mean(mrr))}


# ============================================================
# 3. 注意力分析
# ============================================================

@torch.no_grad()
def attention_stats(model, histories, pairs, layers=(-1,), causal=False,
                    batch_size=256):
    model.eval()
    max_len = model.max_len
    stats = {l: {"past": [], "self": [], "future": [],
                 "f1": [], "f1_2": [], "f1_5": [], "f1_10": [],
                 "fbeyond10": [], "fdist_num": 0.0, "fdist_den": 0.0,
                 "total_mass": []}
             for l in layers}
    for b in range(0, len(pairs), batch_size):
        chunk = pairs[b:b + batch_size]
        B = len(chunk)
        x = torch.full((B, max_len), model.pad, dtype=torch.long)
        positions, starts = [], []
        for i, (hi, start, p) in enumerate(chunk):
            hh = histories[hi][-max_len:]
            x[i, start:] = torch.tensor(hh, dtype=torch.long)
            x[i, p] = model.mask_id
            positions.append(p)
            starts.append(start)
        x = x.to(DEVICE)
        model(x, causal=causal)
        for l in layers:
            attn = model.blocks[l].attn.last_attn.mean(1)  # (B,L,L)
            for i in range(B):
                p = positions[i]
                start = starts[i]
                row = attn[i, p]
                fut = row[p + 1:]
                d = stats[l]
                d["past"].append(row[start:p].sum().item())
                d["self"].append(row[p].item())
                d["total_mass"].append(row.sum().item())
                future = fut.sum().item()
                d["future"].append(future)
                if fut.numel() > 0:
                    d["f1"].append(fut[0].item())
                    d["f1_2"].append(fut[:2].sum().item())
                    d["f1_5"].append(fut[:5].sum().item())
                    d["f1_10"].append(fut[:10].sum().item())
                    d["fbeyond10"].append(fut[10:].sum().item())
                    dist = torch.arange(1, fut.numel() + 1, device=fut.device,
                                        dtype=fut.dtype)
                    d["fdist_num"] += (dist * fut).sum().item()
                    d["fdist_den"] += future
                else:
                    for k in ("f1", "f1_2", "f1_5", "f1_10", "fbeyond10"):
                        d[k].append(0.0)
    out = {}
    for l, d in stats.items():
        out[str(l)] = {
            "past": float(np.mean(d["past"])),
            "self": float(np.mean(d["self"])),
            "future": float(np.mean(d["future"])),
            "f1": float(np.mean(d["f1"])),
            "f1_2": float(np.mean(d["f1_2"])),
            "f1_5": float(np.mean(d["f1_5"])),
            "f1_10": float(np.mean(d["f1_10"])),
            "fbeyond10": float(np.mean(d["fbeyond10"])),
            "future_mean_distance": (d["fdist_num"] / d["fdist_den"]) if d["fdist_den"] > 0 else None,
            "total_mass": float(np.mean(d["total_mass"])),
        }
    return out


# ============================================================
# 4. SASRec + 全目录 softmax (无负采样): 论文"控制采样"的对照
# ============================================================

def train_epoch_softmax_sasrec(model, loader, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for seqs in loader:
        seqs = seqs.to(device)
        input_ids = seqs[:, :-1]
        target_ids = seqs[:, 1:]
        valid = (input_ids != model.pad_value)
        optimizer.zero_grad()
        out = model(input_ids)                             # (B,L,d)
        emb = model.output_embedding().weight[1:NUM_ITEMS + 1]  # (N,d)
        logits = out @ emb.T                               # (B,L,N)
        target = torch.where(valid, target_ids - 1,
                             torch.full_like(target_ids, NUM_ITEMS))
        loss = F.cross_entropy(logits.reshape(-1, NUM_ITEMS),
                               target.reshape(-1), ignore_index=NUM_ITEMS)
        loss.backward()
        optimizer.step()
        total += loss.item() * input_ids.size(0)
        n += input_ids.size(0)
    return total / n


def train_eval_sasrec_softmax(epochs, seed=0, log_every=5, name="sasrec_softmax"):
    set_seed(seed)
    model = gsl.SASRec(NUM_ITEMS, max_len=CFG["max_len"], d_model=CFG["d_model"],
                       n_heads=CFG["n_heads"], n_blocks=CFG["n_blocks"],
                       dropout=CFG["dropout"], tie_emb=False).to(DEVICE)
    ds = gsl.TrainSeqDataset(f"{DATA_DIR}/train/input.txt", CFG["max_len"] + 1, PAD)
    loader = DataLoader(ds, batch_size=CFG["batch_size"], shuffle=True,
                        collate_fn=lambda b: torch.stack(b), num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    for ep in range(epochs):
        t0 = time.time()
        loss = train_epoch_softmax_sasrec(model, loader, opt, DEVICE)
        if (ep + 1) % log_every == 0:
            print(f"  [{name}] ep{ep+1}/{epochs} loss={loss:.4f} ({time.time()-t0:.2f}s)", flush=True)
    _, _, test_loader = gsl.build_dataloaders(DATA_DIR, CFG["batch_size"], CFG["max_len"],
                                              k=1, eval_batch_size=CFG["eval_batch_size"],
                                              num_items=NUM_ITEMS)
    ndcg, rec, mrr = gsl.evaluate(model, test_loader, NUM_ITEMS, DEVICE)
    print(f"  [{name}] NDCG@10={ndcg:.4f} Recall@10={rec:.4f} MRR@10={mrr:.4f}", flush=True)
    return model, {"ndcg": ndcg, "recall": rec, "mrr": mrr}


# ============================================================
# 5. 共现矩阵与负采样
# ============================================================

def build_cooccurrence(input_file, num_items=NUM_ITEMS, window=5):
    """带窗口的 item-item 共现计数 (对称, 对角线为 0)。"""
    C = np.zeros((num_items + 2, num_items + 2), dtype=np.float64)
    for seq in load_histories(input_file):
        n = len(seq)
        for i in range(n):
            a = seq[i]
            js = range(i + 1, min(n, i + window + 1)) if window is not None else range(i + 1, n)
            for j in js:
                b = seq[j]
                C[a, b] += 1
                C[b, a] += 1
    np.fill_diagonal(C, 0)
    return C.astype(np.float32)


class UniformSampler:
    def __init__(self, num_items=NUM_ITEMS, device=DEVICE):
        self.num_items = num_items
        self.device = device

    def sample(self, targets, k):
        B, L = targets.shape
        return torch.randint(1, self.num_items + 1, (B, L, k), device=self.device)


class CooccurrenceSampler:
    """按与正样本的共现频率加权采样: P(j|p) = (1-eps)*C[p,j]/sum + eps/N。"""
    def __init__(self, counts, num_items=NUM_ITEMS, eps=0.1, device=DEVICE):
        counts = counts[1:num_items + 1, 1:num_items + 1].astype(np.float64).copy()
        np.fill_diagonal(counts, 0)
        row_sum = counts.sum(axis=1, keepdims=True)
        probs = np.zeros_like(counts)
        valid = row_sum[:, 0] > 0
        probs[valid] = counts[valid] / row_sum[valid]
        uniform = np.full_like(counts, 1.0 / num_items)
        probs = (1.0 - eps) * probs + eps * uniform
        probs[~valid] = uniform[~valid]
        pmf = np.zeros((num_items + 2, num_items), dtype=np.float32)
        pmf[0] = uniform[0]
        pmf[1:num_items + 1] = probs.astype(np.float32)
        pmf[num_items + 1] = uniform[0]
        self.pmf = torch.from_numpy(np.ascontiguousarray(pmf)).to(device)
        self.num_items = num_items
        self.device = device

    def sample(self, targets, k, chunk=1024):
        B, L = targets.shape
        flat = targets.reshape(-1).clamp(0, self.num_items + 1)
        M = flat.numel()
        out = torch.empty((M, k), dtype=torch.long, device=self.device)
        for s in range(0, M, chunk):
            e = min(M, s + chunk)
            probs = self.pmf[flat[s:e]]
            out[s:e] = torch.multinomial(probs, k, replacement=True) + 1
        return out.view(B, L, k)


class RejectionSampler:
    """均匀采样, 若与正样本共现超过阈值则拒绝重抽。"""
    def __init__(self, counts, num_items=NUM_ITEMS, threshold=5, device=DEVICE):
        rej = np.zeros((num_items + 2, num_items + 2), dtype=bool)
        rej[1:num_items + 1, 1:num_items + 1] = counts[1:num_items + 1, 1:num_items + 1] >= threshold
        np.fill_diagonal(rej, False)
        self.rej = torch.from_numpy(rej).to(device)
        self.num_items = num_items
        self.device = device

    def sample(self, targets, k):
        B, L = targets.shape
        flat = targets.reshape(-1)
        M = flat.numel()
        idx = flat.clamp(1, self.num_items)
        out = torch.randint(1, self.num_items + 1, (M, k), device=self.device)
        for _ in range(100):
            bad = self.rej[idx.unsqueeze(1), out]
            if not bad.any():
                break
            nb = int(bad.sum().item())
            out[bad] = torch.randint(1, self.num_items + 1, (nb,), device=self.device)
        return out.view(B, L, k)


def train_eval_gbce_sampled(name, sampler, k, t, epochs, seed=0, log_every=20):
    set_seed(seed)
    model = gsl.SASRec(NUM_ITEMS, max_len=CFG["max_len"], d_model=CFG["d_model"],
                       n_heads=CFG["n_heads"], n_blocks=CFG["n_blocks"],
                       dropout=CFG["dropout"], tie_emb=False).to(DEVICE)
    ds = gsl.TrainSeqDataset(f"{DATA_DIR}/train/input.txt", CFG["max_len"] + 1, PAD)
    loader = DataLoader(ds, batch_size=CFG["batch_size"], shuffle=True,
                        collate_fn=lambda b: torch.stack(b), num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for seqs in loader:
            seqs = seqs.to(DEVICE)
            input_ids = seqs[:, :-1]
            target_ids = seqs[:, 1:]
            negatives = sampler.sample(target_ids, k)
            opt.zero_grad()
            out = model(input_ids)
            loss, beta = gsl.compute_loss(model, out, input_ids, target_ids,
                                          negatives, NUM_ITEMS, k, t)
            loss.backward()
            opt.step()
            total += loss.item() * input_ids.size(0)
            n += input_ids.size(0)
        if (ep + 1) % log_every == 0:
            print(f"  [{name}] ep{ep+1}/{epochs} loss={total/n:.4f} ({time.time()-t0:.2f}s)", flush=True)
    _, _, test_loader = gsl.build_dataloaders(DATA_DIR, CFG["batch_size"], CFG["max_len"],
                                              k=k, eval_batch_size=CFG["eval_batch_size"],
                                              num_items=NUM_ITEMS)
    ndcg, rec, mrr = gsl.evaluate(model, test_loader, NUM_ITEMS, DEVICE)
    print(f"  [{name}] NDCG@10={ndcg:.4f} Recall@10={rec:.4f} MRR@10={mrr:.4f}", flush=True)
    return model, {"ndcg": ndcg, "recall": rec, "mrr": mrr}


# ============================================================
# 6. 小工具
# ============================================================

def beta_from_t(t, k, num_items=NUM_ITEMS):
    return float(gsl.beta_from_t(t, k, num_items))
