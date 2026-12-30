# -*- coding: utf-8 -*-
"""生成消融图 (k 和 t)。数据来自 ReChorus 复现结果。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "priority1_gSASRec_reproduction" / "figures"

# ============ k 消融 (t=0.75 固定) ============
k_vals = [1, 4, 16, 64, 128, 256]
k_ndcg = [0.1231, 0.1473, 0.1650, 0.1708, 0.1736, 0.1791]

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(k_vals, k_ndcg, "o-", color="tab:blue", markersize=6)
ax.set_xscale("log", base=2)
ax.set_xticks(k_vals)
ax.set_xticklabels([str(k) for k in k_vals])
ax.set_xlabel("负样本数 k (每个正样本)")
ax.set_ylabel("NDCG@10")
ax.set_title("消融: 负样本数 k 的影响 (gBCE, t=0.75)")
ax.grid(alpha=0.3)
for k, v in zip(k_vals, k_ndcg):
    ax.annotate(f"{v:.4f}", (k, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
ax.set_ylim(0.11, 0.19)
fig.tight_layout()
fig.savefig(OUT / "ablation_k.png", dpi=130)
print("saved ablation_k.png")

# ============ t 消融 (k=256 固定) ============
t_vals = [0.0, 0.25, 0.5, 0.75, 1.0]
t_ndcg = [0.1768, 0.1764, 0.1781, 0.1791, 0.1727]

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(t_vals, t_ndcg, "o-", color="tab:orange", markersize=6)
ax.set_xlabel("校准参数 t (k=256)")
ax.set_ylabel("NDCG@10")
ax.set_title("消融: 校准参数 t 的影响 (k=256)")
ax.grid(alpha=0.3)
for t, v in zip(t_vals, t_ndcg):
    ax.annotate(f"{v:.4f}", (t, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
ax.set_xlim(-0.08, 1.08)
ax.set_ylim(0.17, 0.185)
fig.tight_layout()
fig.savefig(OUT / "ablation_t.png", dpi=130)
print("saved ablation_t.png (5 points)")
