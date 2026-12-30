# -*- coding: utf-8 -*-
"""生成已有数据可直接画的图 (主结果对比图 + 优先级3算法对比图)。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
OUT1 = ROOT / "priority1_gSASRec_reproduction" / "figures"
OUT3 = ROOT / "priority3_rechorus_comparison" / "figures"

# ============ 图 1: 主结果对比 (论文主表) ============
models = ["SASRec", "BERT4Rec", "gSASRec"]
scratch_ndcg = [0.0983, 0.1592, 0.1615]      # 从零复现 NDCG@10 (2026-12-18 BERT4Rec/gSASRec 修正后)
rechorus_ndcg = [0.1207, None, 0.1791]       # ReChorus 复现 (无 BERT4Rec)

x = np.arange(len(models))
w = 0.35
fig, ax = plt.subplots(figsize=(6.5, 4))
bars1 = ax.bar(x - w/2, scratch_ndcg, w, label="从零复现 (PyTorch)", color="tab:blue")
# ReChorus 只画 SASRec 和 gSASRec (BERT4Rec 不在 ReChorus)
r_vals = [0.1207, 0.0, 0.1791]
r_mask = [True, False, True]
bars2 = ax.bar([x[0], x[2]], [0.1207, 0.1791], w, label="ReChorus 复现", color="tab:orange")

ax.set_ylabel("NDCG@10")
ax.set_title("gSASRec 论文复现: MovieLens-1M 主结果 (SASRec < BERT4Rec ≈ gSASRec)")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()
ax.grid(axis="y", alpha=0.3)
for b in list(bars1) + list(bars2):
    h = b.get_height()
    if h > 0:
        ax.text(b.get_x() + b.get_width()/2, h + 0.003, f"{h:.4f}", ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(OUT1 / "main_results.png", dpi=130)
print("saved main_results.png")

# ============ 图 2: 优先级3 算法对比 ============
algos = ["GRU4Rec", "NARM", "Caser", "SASRec(BCE)", "gSASRec"]
grocery = [0.0112, 0.0150, 0.0094, None, None]
ml1m = [0.0941, 0.0957, 0.0932, 0.1207, 0.1791]

# 只画三个新增算法在两个数据集上的对比 (SASRec/gSASRec 作为参考标注)
fig, ax = plt.subplots(figsize=(6.5, 4))
datasets = ["Grocery_and_Gourmet_Food", "MovieLens-1M"]
grocery_vals = [0.0112, 0.0150, 0.0094]
ml1m_vals = [0.0941, 0.0957, 0.0932]
x = np.arange(len(algos[:3]))
ax.bar(x - w/2, grocery_vals, w, label="Grocery_and_Gourmet_Food", color="tab:green")
ax.bar(x + w/2, ml1m_vals, w, label="MovieLens-1M", color="tab:purple")
ax.set_ylabel("NDCG@10")
ax.set_title("ReChorus 框架内序列推荐算法对比 (全量排序)")
ax.set_xticks(x)
ax.set_xticklabels(algos[:3])
ax.legend()
ax.grid(axis="y", alpha=0.3)
for i, v in enumerate(grocery_vals):
    ax.text(x[i]-w/2, v+0.0005, f"{v:.4f}", ha="center", fontsize=9)
for i, v in enumerate(ml1m_vals):
    ax.text(x[i]+w/2, v+0.002, f"{v:.4f}", ha="center", fontsize=9)
# 参考线: SASRec/gSASRec 在 ML1M 的 NDCG@10
ax.axhline(0.1207, color="tab:red", ls="--", lw=1, label="SASRec(BCE) ML1M=0.1207")
ax.axhline(0.1791, color="tab:blue", ls="--", lw=1, label="gSASRec ML1M=0.1791")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT3 / "algorithms_comparison.png", dpi=130)
print("saved algorithms_comparison.png")
