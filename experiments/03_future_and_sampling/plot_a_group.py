# -*- coding: utf-8 -*-
"""为 A 组实验结果生成图表（读取 night_results.json）。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
with open(HERE / "night_results.json", encoding="utf-8") as f:
    R = json.load(f)

# ---------- A1 ----------
keys = ["a1_window_0", "a1_window_1", "a1_window_2", "a1_window_3",
        "a1_window_5", "a1_window_8", "bert_single_bi"]
labels = ["0", "1", "2", "3", "5", "8", "∞"]
ndcg = [R[k]["ndcg"] for k in keys]
recall = [R[k]["recall"] for k in keys]
mrr = [R[k]["mrr"] for k in keys]
x = np.arange(len(labels))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(x, ndcg, "o-", color="tab:blue")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlabel("右侧可见未来 item 数 M")
ax.set_ylabel("NDCG@10")
ax.set_title("A1 未来窗口截断：NDCG@10")
ax.grid(alpha=0.3)
for xi, yi in zip(x, ndcg):
    ax.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8)

ax = axes[1]
ax.plot(x, recall, "s-", color="tab:orange", label="Recall@10")
ax.plot(x, mrr, "^-", color="tab:green", label="MRR@10")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlabel("右侧可见未来 item 数 M")
ax.set_ylabel("指标")
ax.set_title("A1 未来窗口截断：Recall / MRR")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "a1_window.png", dpi=130)
plt.close(fig)

# ---------- A1 seed comparison (if seed=1 replication exists) ----------
seed1_file = HERE / "a1_replication_seed1.json"
if seed1_file.exists():
    with open(seed1_file, encoding="utf-8") as f:
        R1 = json.load(f)["results"]
    ndcg1 = [R1[k]["ndcg"] for k in keys]
    recall1 = [R1[k]["recall"] for k in keys]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, y0, y1, title in [
        (axes[0], ndcg, ndcg1, "A1 复验：NDCG@10"),
        (axes[1], recall, recall1, "A1 复验：Recall@10"),
    ]:
        ax.plot(x, y0, "o-", label="seed=0")
        ax.plot(x, y1, "s-", label="seed=1")
        ax.plot(x, (np.array(y0) + np.array(y1)) / 2, "k--", alpha=0.7, label="mean")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("右侧可见未来 item 数 M")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "a1_window_seeds.png", dpi=130)
    plt.close(fig)
    print("saved a1_window_seeds.png")


# ---------- A2 / A3 ----------
samplers = ["uniform", "cooc_near", "reject_high_cooc"]
names = ["uniform", "cooc（near）", "reject（剔除高共现）"]
t075 = [R["sampling_uniform_k64_t0.75"], R["sampling_cooc_k64_t0.75"],
        R["sampling_reject_k64_t0.75"]]
t0 = [R["sampling_uniform_k64_t0.0"], R["sampling_cooc_k64_t0.0"],
      R["sampling_reject_k64_t0.0"]]
x = np.arange(len(samplers))
w = 0.35

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric, title in [(axes[0], "ndcg", "NDCG@10"), (axes[1], "recall", "Recall@10")]:
    v075 = [d[metric] for d in t075]
    v0 = [d[metric] for d in t0]
    b1 = ax.bar(x - w / 2, v075, w, label="t=0.75", color="tab:blue")
    b2 = ax.bar(x + w / 2, v0, w, label="t=0", color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(title)
    ax.set_title(f"A2/A3 负采样对照：{title}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.002, f"{h:.3f}",
                    ha="center", fontsize=7)
fig.tight_layout()
fig.savefig(HERE / "sampling_compare.png", dpi=130)
plt.close(fig)

print("saved a1_window.png and sampling_compare.png")
