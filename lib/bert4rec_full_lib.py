# -*- coding: utf-8 -*-
"""gSASRec 论文使用的 FullBERT BERT4Rec 等价实现（PyTorch）。

论文官方代码（asash/gSASRec）中，BERT4Rec baseline 用的是 HuggingFace
`BertConfig` + `TFBertForMaskedLM`，核心配置为：
  hidden_size=128, intermediate_size=128, num_attention_heads=2,
  num_hidden_layers=3, dropout=0.2, gelu,
  max_position_embeddings=2*max_len, type_vocab_size=2,
  mask 概率 0.2, 每条序列最多 mask 20 个位置, 左侧 padding,
  Adam(lr=1e-3), batch_size=64, max_batches_per_epoch=64,
  early_stop_epochs=200。

本文件用 PyTorch 重写该结构：
  - BERT 风格 Post-LN Transformer block（GELU、4x? 这里按官方 intermediate_size=128）
  - 词 embedding + position embedding + token type embedding + embedding LayerNorm
  - MLM head：Linear -> GELU -> LayerNorm -> 与 item embedding 绑定 -> bias
  - 20% mask，单条最多 20 个 mask（默认）
  - 左 padding，position ids 从 1 开始（官方为 1..L）

说明：
  官方 FullBERT 代码调用 TFBertForMaskedLM 时没有显式传 attention_mask；
  这里保留标准的 padding mask（更符合 BERT4Rec 的通常实现）。
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gsasrec_lib import MultiHeadSelfAttention


class FullBERTBlock(nn.Module):
    """Post-LN BERT encoder block: Attention -> LayerNorm, FFN(GELU) -> LayerNorm."""
    def __init__(self, d_model, n_heads, dropout, intermediate_size):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.attn_dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-12)
        self.ff = nn.Sequential(
            nn.Linear(d_model, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, d_model),
        )
        self.ff_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-12)

    def forward(self, h, attn_mask, pad_mask):
        h = self.norm1(h + self.attn_dropout(self.attn(h, attn_mask, pad_mask)))
        h = self.norm2(h + self.ff_dropout(self.ff(h)))
        return h


class FullBERT4Rec(nn.Module):
    """FullBERT BERT4Rec。item id: 1..N, 0 弃用, pad=N+1, mask=N+2。"""
    def __init__(self, num_items, max_len=200, d_model=128, n_heads=2, n_blocks=3,
                 dropout=0.2, intermediate_size=128, max_position_embeddings=400):
        super().__init__()
        self.num_items = num_items
        self.pad = num_items + 1
        self.mask_id = num_items + 2
        self.max_len = max_len
        self.d_model = d_model

        self.word_emb = nn.Embedding(num_items + 3, d_model)
        self.pos_emb = nn.Embedding(max_position_embeddings, d_model)
        self.type_emb = nn.Embedding(2, d_model)
        self.emb_norm = nn.LayerNorm(d_model, eps=1e-12)
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            FullBERTBlock(d_model, n_heads, dropout, intermediate_size)
            for _ in range(n_blocks)
        ])

        # BERT MLM head 的 transform：dense -> gelu -> LayerNorm
        self.mlm_dense = nn.Linear(d_model, d_model)
        self.mlm_norm = nn.LayerNorm(d_model, eps=1e-12)
        self.mlm_bias = nn.Parameter(torch.zeros(num_items + 3))
        self._init_weights()

    @property
    def item_emb(self):
        # 兼容依赖 model.item_emb 的旧版工具/分析函数；不重复注册参数。
        return self.word_emb

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.mlm_bias)

    def encode(self, x, causal=False, lookahead=None, mask_pad=True):
        B, L = x.shape
        pad_mask = (x == self.pad)
        pos = torch.arange(1, L + 1, device=x.device).unsqueeze(0)
        type_ids = torch.zeros_like(x)
        h = self.word_emb(x) + self.pos_emb(pos) + self.type_emb(type_ids)
        h = self.emb_dropout(self.emb_norm(h))
        if lookahead is not None:
            attn_mask = torch.triu(
                torch.ones(L, L, device=x.device, dtype=torch.bool),
                diagonal=int(lookahead) + 1,
            )
        elif causal:
            attn_mask = ~torch.tril(
                torch.ones(L, L, device=x.device, dtype=torch.bool)
            )
        else:
            attn_mask = torch.zeros(L, L, device=x.device, dtype=torch.bool)
        pad_for_attn = pad_mask if mask_pad else torch.zeros_like(pad_mask)
        for blk in self.blocks:
            h = blk(h, attn_mask, pad_for_attn)
        return h

    def forward(self, x, causal=False, lookahead=None):
        return self.encode(x, causal=causal, lookahead=lookahead)

    def mlm_transform(self, h):
        return self.mlm_norm(F.gelu(self.mlm_dense(h)))

    def logits(self, h):
        """h: (..., d) -> (..., V) logits，使用与 word embedding 绑定的 decoder。"""
        return self.mlm_transform(h) @ self.word_emb.weight.T + self.mlm_bias


def collate_fullbert_mask(batch, pad, mask_id, max_len, mask_ratio=0.2,
                          max_predictions_per_seq=20):
    """FullBERT 的 mask 采样：20% 有效位置，单条最多 20 个 mask。

    返回 (padded, mask_pos, mask_label)；mask_pos/label 形状 (B, M)，
    无 mask 的槽位用 -1 填充。序列左 padding。
    """
    B = len(batch)
    lengths = [min(len(s), max_len) for s in batch]
    padded = torch.full((B, max_len), pad, dtype=torch.long)
    for i, s in enumerate(batch):
        n = lengths[i]
        padded[i, max_len - n:] = s[-n:]

    M = max_predictions_per_seq
    mask_pos = torch.full((B, M), -1, dtype=torch.long)
    mask_label = torch.full((B, M), -1, dtype=torch.long)
    for i in range(B):
        n = lengths[i]
        start = max_len - n
        cand = list(range(start, max_len))
        nmask = min(M, max(1, int(round(n * mask_ratio))))
        chosen = np.random.choice(cand, size=min(nmask, len(cand)), replace=False)
        for j, p in enumerate(chosen):
            mask_pos[i, j] = p
            mask_label[i, j] = padded[i, p]
            padded[i, p] = mask_id
    return padded, mask_pos, mask_label


def fullbert_loss(model, h, mask_pos, mask_label):
    valid = mask_pos >= 0
    pos = mask_pos.clamp(min=0)
    B = h.size(0)
    h_masked = h[torch.arange(B).unsqueeze(1), pos]      # (B, M, d)
    logits = model.logits(h_masked)                       # (B, M, V)
    return F.cross_entropy(logits[valid], mask_label[valid], reduction="mean")


def train_epoch_fullbert(model, loader, optimizer, device, lookahead=None):
    model.train()
    total, n = 0.0, 0
    for padded, mask_pos, mask_label in loader:
        padded = padded.to(device)
        mask_pos = mask_pos.to(device)
        mask_label = mask_label.to(device)
        h = model(padded, lookahead=lookahead)
        loss = fullbert_loss(model, h, mask_pos, mask_label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * padded.size(0)
        n += padded.size(0)
    return total / n


@torch.no_grad()
def evaluate_fullbert(model, test_input_file, test_output_file, device,
                      batch_size=256, topk=10, lookahead=None):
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
        h = model.encode(x, lookahead=lookahead)
        scores = model.logits(h[:, max_len - 1, :])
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
