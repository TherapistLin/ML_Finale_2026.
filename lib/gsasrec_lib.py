# -*- coding: utf-8 -*-
"""
gSASRec 复现的核心代码库
========================

论文: gSASRec: Reducing Overconfidence in Sequential Recommendation
      Trained with Negative Sampling (RecSys 2023, Petrov & Macdonald)

本文件实现了:
  1. SASRec 模型 (单向 Transformer + 序列左移训练任务)
  2. 负采样 (uniform sampling) 与 BCE 损失
  3. gBCE 损失 (广义二值交叉熵) 与 gSASRec
  4. 训练 / 评估 (NDCG@10, Recall@10, MRR@10, 全量排序)
  5. 过度自信 (overconfidence) 可视化

说明: 本实现是一个"教学版"干净重写, 与官方代码 (asash/gSASRec-pytorch)
在架构与公式上保持一致, 但去掉了官方代码里一些历史遗留的写法
(例如多头的共享线性层技巧, 这里用标准多头注意力实现)。
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. 数据
# ============================================================

class TrainSeqDataset(Dataset):
    """训练数据集: 每个样本是一个用户按时间排序的 item 序列。

    序列会被左填充到 max_len+1 长度, 训练时用 [:-1] 作输入、[1:] 作标签,
    即"序列左移" (sequence shifting)。
    """
    def __init__(self, input_file, max_len, pad_value):
        with open(input_file, encoding="utf-8") as f:
            self.seqs = [list(map(int, line.split())) for line in f if line.strip()]
        self.max_len = max_len          # 这里传的是 max_len + 1
        self.pad = pad_value

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        s = self.seqs[i]
        if len(s) > self.max_len:
            s = s[-self.max_len:]
        else:
            s = [self.pad] * (self.max_len - len(s)) + s
        return torch.tensor(s, dtype=torch.long)


class EvalSeqDataset(Dataset):
    """评估数据集: 每个样本 = (用户历史序列, 已交互 item 集合, 目标 item)。"""
    def __init__(self, input_file, output_file, max_len, pad_value):
        with open(input_file, encoding="utf-8") as f:
            self.inputs = [list(map(int, line.split())) for line in f if line.strip()]
        with open(output_file, encoding="utf-8") as f:
            self.outputs = [int(line.strip()) for line in f if line.strip()]
        self.max_len = max_len
        self.pad = pad_value

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, i):
        s = self.inputs[i]
        rated = set(s)
        if len(s) > self.max_len:
            s = s[-self.max_len:]
        else:
            s = [self.pad] * (self.max_len - len(s)) + s
        return (torch.tensor(s, dtype=torch.long),
                rated,
                torch.tensor(self.outputs[i], dtype=torch.long))


def collate_train(batch, pad_value, num_negatives):
    """训练 collate: 拼 batch 并采样负样本。

    负样本从 item id [1, num_items] 中均匀随机采样 (uniform sampling)。
    """
    seqs = torch.stack(batch, dim=0)                       # (B, max_len+1)
    negatives = torch.randint(1, pad_value,               # [1, num_items]
                              (seqs.size(0), seqs.size(1), num_negatives))
    return seqs, negatives


def collate_eval(batch):
    seqs = torch.stack([b[0] for b in batch], dim=0)
    rated = [b[1] for b in batch]
    targets = torch.stack([b[2] for b in batch], dim=0)
    return seqs, rated, targets


# ============================================================
# 2. 模型 (SASRec)
# ============================================================

class MultiHeadSelfAttention(nn.Module):
    """标准因果多头自注意力 (单向, 只看左边)。"""
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, attn_mask, pad_mask):
        B, L, D = h.shape
        Q = self.wq(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)  # (B,H,L,dh)
        K = self.wk(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        V = self.wv(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B,H,L,L)
        # 因果 mask: 每个位置只能看到自己及左边
        scores = scores.masked_fill(attn_mask[None, None, :, :], float("-inf"))
        # padding mask: 不能看到 padding 位置
        scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))

        # 关键: 全 -inf 行 (padding 位置) 的 softmax 会产生 NaN,
        # 用 nan_to_num 置 0, 同时切断 NaN 梯度, 保证训练稳定。
        attn_probs = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        self.last_attn = attn_probs.detach()   # 供注意力分析使用
        attn = self.dropout(attn_probs)
        out = attn @ V                                            # (B,H,L,dh)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.wo(out)


class TransformerBlock(nn.Module):
    """一个 Transformer 解码器块: Pre-LN + 因果自注意力 + FFN。"""
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, attn_mask, pad_mask):
        h = h + self.dropout(self.attn(self.norm1(h), attn_mask, pad_mask))
        h = h + self.dropout(self.ff(self.norm2(h)))
        return h


class SASRec(nn.Module):
    """SASRec: 基于单向 Transformer 的序列推荐模型。

    注意: 本实现默认使用"独立的输出 embedding" (tie_emb=False),
    这与论文 / 官方 gSASRec 一致 (有助于收敛)。
    """
    def __init__(self, num_items, max_len=200, d_model=128, n_heads=1,
                 n_blocks=2, dropout=0.5, tie_emb=False):
        super().__init__()
        self.num_items = num_items
        self.pad_value = num_items + 1            # padding 用 num_items+1
        self.d_model = d_model

        self.item_emb = nn.Embedding(num_items + 2, d_model)   # 0 弃用, 1..N, N+1 pad
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, dropout) for _ in range(n_blocks)]
        )
        self.norm = nn.LayerNorm(d_model)

        self.tie_emb = tie_emb
        if not tie_emb:
            self.output_emb = nn.Embedding(num_items + 2, d_model)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def output_embedding(self):
        return self.item_emb if self.tie_emb else self.output_emb

    def forward(self, x):
        """x: (B, L) item id 序列 (含左填充)。返回 (B, L, d_model)。"""
        B, L = x.shape
        pad_mask = (x != self.pad_value)                       # (B, L) True=有效
        pos = torch.arange(L, device=x.device).unsqueeze(0)
        h = self.item_emb(x) + self.pos_emb(pos)
        h = self.dropout(h)

        attn_mask = ~torch.tril(torch.ones(L, L, device=x.device, dtype=torch.bool))
        for blk in self.blocks:
            h = blk(h, attn_mask, ~pad_mask)
        h = self.norm(h)
        # 把 padding 位置的隐表示清零, 避免影响打分 (最后一个位置一定是真实 token)
        h = h * pad_mask.unsqueeze(-1).float()
        return h

    def score_all(self, x):
        """返回每个用户最后一个位置对所有 item 的打分 (B, num_items+2)。"""
        h = self.forward(x)
        last = h[:, -1, :]                                     # (B, d)
        return last @ self.output_embedding().weight.T         # (B, num_items+2)


# ============================================================
# 3. 损失: BCE 与 gBCE
# ============================================================

def beta_from_t(t, k, num_items):
    """由校准参数 t 和负采样率 alpha=k/(num_items-1) 计算 gBCE 的幂 beta。

    beta = alpha * ( t * (1 - 1/alpha) + 1/alpha )
         = 1 - t * (1 - alpha)
    当 t=0 时 beta=1, gBCE 退化为标准 BCE。
    """
    alpha = k / (num_items - 1)
    return alpha * ((1.0 - 1.0 / alpha) * t + 1.0 / alpha)


def gbce_transform(pos_logits, beta):
    """把正样本 logit s+ 变换为 gamma(s+), 使得
    BCE_with_logits(gamma(s+), 1) == -beta * log(sigmoid(s+)).

    gamma(s+) = log( 1 / (sigmoid(s+)^(-beta) - 1) )
    """
    eps = 1e-10
    p = torch.clamp(torch.sigmoid(pos_logits.double()), eps, 1.0 - eps)
    p_adj = torch.clamp(p.pow(-beta), 1.0 + eps, torch.finfo(torch.float64).max)
    to_log = torch.clamp(1.0 / (p_adj - 1.0), eps, torch.finfo(torch.float64).max)
    return to_log.log().float()


def compute_loss(model, model_out, input_ids, target_ids, negatives,
                 num_items, k, t):
    """计算 gBCE 损失。

    参数:
        model_out : (B, L, d) 输入序列每个位置的隐表示
        input_ids : (B, L)  输入序列 (用于计算 padding mask)
        target_ids: (B, L)  每个位置要预测的正样本 (下一个 item)
        negatives : (B, L, k) 每个位置采样的 k 个负样本
        k         : 负样本数
        t         : 校准参数 (t=0 => BCE)
    """
    pad = model.pad_value
    mask = (input_ids != pad).float()                          # (B, L)

    # 拼接 [正样本, k 个负样本] 并查 embedding
    pos_neg_ids = torch.cat([target_ids.unsqueeze(-1), negatives], dim=-1)  # (B,L,1+k)
    emb = model.output_embedding()(pos_neg_ids)                # (B,L,1+k,d)
    logits = torch.einsum("bld,blnd->bln", model_out, emb)     # (B,L,1+k)

    gt = torch.zeros_like(logits)
    gt[:, :, 0] = 1.0

    beta = beta_from_t(t, k, num_items)
    pos_logits = logits[:, :, 0:1]
    neg_logits = logits[:, :, 1:]
    pos_transformed = gbce_transform(pos_logits, beta)
    all_logits = torch.cat([pos_transformed, neg_logits], dim=-1)

    loss_per_pos = F.binary_cross_entropy_with_logits(
        all_logits, gt, reduction="none").mean(-1)             # (B, L)
    loss = (loss_per_pos * mask).sum() / mask.sum()
    return loss, beta


# ============================================================
# 4. 训练
# ============================================================

def train_epoch(model, loader, num_items, k, t, optimizer, device):
    model.train()
    total_loss = 0.0
    n = 0
    for seqs, negatives in loader:
        seqs, negatives = seqs.to(device), negatives.to(device)
        input_ids = seqs[:, :-1]                               # 左移输入
        target_ids = seqs[:, 1:]                               # 左移标签
        negatives = negatives[:, 1:, :]                        # 对齐
        optimizer.zero_grad()
        model_out = model(input_ids)
        loss, beta = compute_loss(model, model_out, input_ids,
                                  target_ids, negatives, num_items, k, t)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * input_ids.size(0)
        n += input_ids.size(0)
    return total_loss / n


def build_dataloaders(data_dir, batch_size, max_len, k, eval_batch_size, num_items):
    """构建训练 / 验证 / 测试 dataloader。"""
    pad = num_items + 1
    train_ds = TrainSeqDataset(str(Path(data_dir) / "train" / "input.txt"),
                               max_len + 1, pad)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=lambda b: collate_train(b, pad, k))
    val_ds = EvalSeqDataset(str(Path(data_dir) / "val" / "input.txt"),
                            str(Path(data_dir) / "val" / "output.txt"),
                            max_len, pad)
    test_ds = EvalSeqDataset(str(Path(data_dir) / "test" / "input.txt"),
                             str(Path(data_dir) / "test" / "output.txt"),
                             max_len, pad)
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size,
                            collate_fn=collate_eval)
    test_loader = DataLoader(test_ds, batch_size=eval_batch_size,
                             collate_fn=collate_eval)
    return train_loader, val_loader, test_loader


# ============================================================
# 5. 评估 (全量 / unsampled 指标)
# ============================================================

@torch.no_grad()
def evaluate(model, loader, num_items, device, topk=10, filter_rated=True):
    """全量排序评估: 对每个用户, 对全部 item 打分, 取 top-k, 算 NDCG/Recall/MRR。

    返回 (ndcg@k, recall@k, mrr@k) 三个平均指标。
    """
    model.eval()
    ndcg_list, recall_list, mrr_list = [], [], []
    for seqs, rated, targets in loader:
        seqs, targets = seqs.to(device), targets.to(device)
        scores = model.score_all(seqs)                         # (B, num_items+2)
        scores[:, 0] = float("-inf")                           # 屏蔽 id 0
        scores[:, num_items + 1] = float("-inf")               # 屏蔽 padding
        if filter_rated:
            for i, r in enumerate(rated):
                for j in r:
                    scores[i, j] = float("-inf")
        _, topk_idx = torch.topk(scores, topk, dim=1)          # (B, topk)

        for i in range(seqs.size(0)):
            tgt = targets[i].item()
            pred = topk_idx[i].tolist()
            if tgt in pred:
                rank = pred.index(tgt) + 1
                mrr_list.append(1.0 / rank)
                recall_list.append(1.0)
                ndcg_list.append(1.0 / math.log2(rank + 1))
            else:
                mrr_list.append(0.0)
                recall_list.append(0.0)
                ndcg_list.append(0.0)
    return float(np.mean(ndcg_list)), float(np.mean(recall_list)), float(np.mean(mrr_list))


# ============================================================
# 6. 过度自信可视化
# ============================================================

@torch.no_grad()
def ranked_probs(model, seq, num_items, beta=None, topk=50):
    """返回某用户打分最高的 topk 个 item 的"预测概率"。

    对 BCE 训练的 SASRec, 概率 = sigmoid(score);
    对 gSASRec, 概率 = sigmoid(score)^beta (gBCE 建模的概率)。
    """
    model.eval()
    dev = next(model.parameters()).device
    x = torch.tensor(seq, dtype=torch.long).unsqueeze(0).to(dev)
    scores = model.score_all(x)[0]                             # (num_items+2)
    scores = scores[1:num_items + 1]                           # 只看 1..N
    top_vals, _ = torch.topk(scores, topk)
    probs = torch.sigmoid(top_vals)
    if beta is not None:
        probs = probs.pow(beta)
    return top_vals.cpu().numpy(), probs.cpu().numpy()
