# -*- coding: utf-8 -*-
"""
BERT4Rec 及"单向 vs 双向注意力"变体。

论文: BERT4Rec (Sun et al., CIKM 2019) —— 双向 Transformer + Cloze + 全目录 softmax (无负采样)。

本文件实现三种"未来信息"处理方式, 用于对照实验:
  - future_mode='bi'     : 双向注意力 (mask 位置可看全部), 即标准 BERT4Rec
  - future_mode='causal' : 因果注意力 (mask 位置只看自己及左边), 模拟真·单向
  - future_mode='shuffle': 双向注意力, 但 mask 位置之后的所有输入被随机打乱
                           (未来 item 的"内容"保留、但"顺序"丢失)
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from gsasrec_lib import TransformerBlock


class BERT4Rec(nn.Module):
    """双向 Transformer 编码器。item id: 1..N, pad=N+1, mask=N+2。"""
    def __init__(self, num_items, max_len=200, d_model=128, n_heads=1, n_blocks=2, dropout=0.5):
        super().__init__()
        self.num_items = num_items
        self.pad = num_items + 1
        self.mask_id = num_items + 2
        self.max_len = max_len
        self.d_model = d_model
        self.item_emb = nn.Embedding(num_items + 3, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, dropout) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d_model)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, x, causal=False, lookahead=None):
        """x: (B, L) item 序列 (含 MASK 与左填充)。返回 (B, L, d)。

        lookahead: 允许每个 query 最多看未来 lookahead 个位置;
                   None 表示使用 causal 参数 (False=完整双向, True=因果)。
                   lookahead=0 等价于因果注意力, lookahead=1 为 1 步未来。
        """
        B, L = x.shape
        pad_mask = (x == self.pad)                      # (B, L) True=pad
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.item_emb(x) + self.pos_emb(pos)
        h = self.dropout(h)
        if lookahead is not None:
            # 屏蔽 j > i + lookahead 的 key; 上三角 (diagonal=lookahead+1)
            attn_mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool),
                                   diagonal=int(lookahead) + 1)
        elif causal:
            attn_mask = ~torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool))
        else:
            attn_mask = torch.zeros(L, L, device=x.device, dtype=torch.bool)  # 全 False = 双向
        for blk in self.blocks:
            h = blk(h, attn_mask, pad_mask)
        return self.norm(h)


# ============================================================
# 训练数据 + collate
# ============================================================

class BERTTrainDataset(Dataset):
    """加载每个用户的完整训练序列 (变长)。"""
    def __init__(self, input_file):
        with open(input_file, encoding="utf-8") as f:
            self.seqs = [list(map(int, l.split())) for l in f if l.strip()]

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        return torch.tensor(self.seqs[i], dtype=torch.long)


def collate_single_mask(batch, pad, mask_id, max_len, future_mode):
    """单 mask 版本: 每个序列随机 mask 一个"中间"位置, 保证有过去和未来。
    返回 (padded, mask_pos, mask_label), 各为 (B, max_len) / (B,) / (B,)。"""
    B = len(batch)
    lengths = [min(len(s), max_len) for s in batch]
    padded = torch.full((B, max_len), pad, dtype=torch.long)
    for i, s in enumerate(batch):
        n = lengths[i]
        padded[i, max_len - n:] = s[-n:]

    mask_pos = torch.zeros(B, 1, dtype=torch.long)
    mask_label = torch.zeros(B, 1, dtype=torch.long)
    for i in range(B):
        n = lengths[i]
        start = max_len - n
        # 选一个中间位置 k (1..n-2), 保证左右都有 item; 序列过短则退化为 start
        if n >= 3:
            k = int(np.random.randint(1, n - 1))
        else:
            k = 0
        p = start + k
        mask_label[i, 0] = padded[i, p]
        padded[i, p] = mask_id
        mask_pos[i, 0] = p
        # shuffle future: 把 p 之后的有效 item 随机重排 (pad 保持不动)
        if future_mode == "shuffle":
            f_end = start + n          # 有效区结束 (不含 pad)
            if f_end > p + 1:
                future = padded[i, p + 1:f_end].clone()
                perm = torch.randperm(future.numel())
                padded[i, p + 1:f_end] = future[perm]
    return padded, mask_pos, mask_label


def collate_15pct_mask(batch, pad, mask_id, max_len):
    """标准 BERT4Rec: 随机 mask ~15% 的有效位置。
    返回 (padded, mask_pos, mask_label), mask_pos/mask_label 为 (B, M) 用 -1 填充。"""
    B = len(batch)
    lengths = [min(len(s), max_len) for s in batch]
    padded = torch.full((B, max_len), pad, dtype=torch.long)
    for i, s in enumerate(batch):
        n = lengths[i]
        padded[i, max_len - n:] = s[-n:]

    M = max(1, int(max_len * 0.15))
    mask_pos = torch.full((B, M), -1, dtype=torch.long)
    mask_label = torch.full((B, M), -1, dtype=torch.long)
    for i in range(B):
        n = lengths[i]
        start = max_len - n
        cand = list(range(start, start + n))
        nmask = max(1, int(n * 0.15))
        chosen = np.random.choice(cand, size=min(nmask, len(cand)), replace=False)
        for j, p in enumerate(chosen):
            mask_pos[i, j] = p
            mask_label[i, j] = padded[i, p]
            padded[i, p] = mask_id
    return padded, mask_pos, mask_label


def bert_loss(model, h, mask_pos, mask_label):
    """Cloze 交叉熵损失: 对 mask 位置做全目录 softmax。"""
    valid = mask_pos >= 0
    pos = mask_pos.clamp(min=0)
    B = h.size(0)
    h_masked = h[torch.arange(B).unsqueeze(1), pos]          # (B, M, d)
    logits = h_masked @ model.item_emb.weight.T              # (B, M, N+3)
    logits[:, :, 0] = float("-inf")
    logits[:, :, model.pad] = float("-inf")
    logits[:, :, model.mask_id] = float("-inf")
    loss = F.cross_entropy(logits[valid], mask_label[valid], reduction="mean")
    return loss


# ============================================================
# 训练 & 评测
# ============================================================

def train_epoch_bert(model, loader, future_mode, optimizer, device, lookahead=None):
    model.train()
    total, n = 0.0, 0
    causal = (future_mode == "causal")
    for padded, mask_pos, mask_label in loader:
        padded = padded.to(device)
        mask_pos = mask_pos.to(device)
        mask_label = mask_label.to(device)
        h = model(padded, causal=causal, lookahead=lookahead)
        loss = bert_loss(model, h, mask_pos, mask_label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * padded.size(0)
        n += padded.size(0)
    return total / n


@torch.no_grad()
def evaluate_bert(model, test_input_file, test_output_file, device, batch_size=256, topk=10, lookahead=None):
    """leave-one-out 全量排序评测: 历史末尾补 MASK, 预测目标 item。"""
    model.eval()
    with open(test_input_file, encoding="utf-8") as f:
        histories = [list(map(int, l.split())) for l in f if l.strip()]
    with open(test_output_file, encoding="utf-8") as f:
        targets = [int(l.strip()) for l in f if l.strip()]
    max_len = model.max_len
    ndcg_l, rec_l, mrr_l = [], [], []
    for b in range(0, len(histories), batch_size):
        hists = histories[b:b + batch_size]
        tgts = targets[b:b + batch_size]
        B = len(hists)
        x = torch.full((B, max_len), model.pad, dtype=torch.long)
        rated = []
        for i, hh in enumerate(hists):
            rated.append(set(hh))
            hh = hh[-(max_len - 1):]
            x[i, max_len - 1 - len(hh):max_len - 1] = torch.tensor(hh, dtype=torch.long)
            x[i, max_len - 1] = model.mask_id
        x = x.to(device)
        h = model(x, causal=False, lookahead=lookahead)
        scores = h[:, max_len - 1, :] @ model.item_emb.weight.T   # (B, N+3)
        scores[:, 0] = float("-inf")
        scores[:, model.pad] = float("-inf")
        scores[:, model.mask_id] = float("-inf")
        for i, r in enumerate(rated):
            for j in r:
                scores[i, j] = float("-inf")
        _, topk_idx = torch.topk(scores, topk, dim=1)
        for i in range(B):
            tgt = tgts[i]
            pred = topk_idx[i].tolist()
            if tgt in pred:
                rank = pred.index(tgt) + 1
                mrr_l.append(1.0 / rank)
                rec_l.append(1.0)
                ndcg_l.append(1.0 / math.log2(rank + 1))
            else:
                mrr_l.append(0.0)
                rec_l.append(0.0)
                ndcg_l.append(0.0)
    return float(np.mean(ndcg_l)), float(np.mean(rec_l)), float(np.mean(mrr_l))
