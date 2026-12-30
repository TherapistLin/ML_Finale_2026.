# -*- coding: utf-8 -*-
"""生成报告用的修正版 B 组与注意力诊断图。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- data ----------
b_conv = json.loads((ROOT / "experiments/02_attention_direction/b_group_convergence_results.json").read_text(encoding="utf-8"))["results"]
fullbert = json.loads((ROOT / "experiments/02_attention_direction/bert4rec_full_results.json").read_text(encoding="utf-8"))
a0 = json.loads((ROOT / "experiments/03_future_and_sampling/a1_fullbert_seed0.json").read_text(encoding="utf-8"))["results"]
a1 = json.loads((ROOT / "experiments/03_future_and_sampling/a1_fullbert_seed1.json").read_text(encoding="utf-8"))["results"]
l0 = json.loads((ROOT / "experiments/02_attention_direction/lookahead_fullbert_results.json").read_text(encoding="utf-8"))["results"]
l1 = json.loads((ROOT / "experiments/02_attention_direction/lookahead_fullbert_results_seed1.json").read_text(encoding="utf-8"))["results"]
c = json.loads((ROOT / "experiments/03_future_and_sampling/c_fullbert_results.json").read_text(encoding="utf-8"))
b4_0 = json.loads((ROOT / "experiments/02_attention_direction/b4_fullbert_results.json").read_text(encoding="utf-8"))
b4_1 = json.loads((ROOT / "experiments/02_attention_direction/b4_fullbert_results_seed1.json").read_text(encoding="utf-8"))

std_names = ["gSASRec\n(单向 Next-Item)", "SASRec-softmax\n(单向 Next-Item)", "BERT4Rec\n(双向 Cloze)"]
std_vals = [b_conv["b1_gsasrec"]["ndcg"], b_conv["b5_sasrec_softmax"]["ndcg"], fullbert["ndcg"]]
std_colors = ["#2ca02c", "#1f77b4", "#ff7f0e"]

b3 = [a0["bert_single_bi"]["ndcg"], a1["bert_single_bi"]["ndcg"]]
b4 = [b4_0["ndcg"], b4_1["ndcg"]]

# ---------- direction comparison ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.65, 1]})
ax = axes[0]
x = np.arange(len(std_names))
bars = ax.bar(x, std_vals, width=0.58, color=std_colors)
ax.set_xticks(x)
ax.set_xticklabels(std_names, fontsize=9)
ax.set_ylim(0.145, 0.172)
ax.set_ylabel("NDCG@10")
ax.set_title("修正后标准模型对比")
ax.grid(axis="y", alpha=0.3)
for b, v in zip(bars, std_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.4f}", ha="center", fontsize=9)

ax = axes[1]
bar2 = ax.bar(["单-mask 双向", "单-mask+shuffle"], [np.mean(b3), np.mean(b4)],
              width=0.5, color=["#9467bd", "#8c564b"])
for i, vals in enumerate([b3, b4]):
    ax.scatter([i] * 2, vals, color="black", s=18, zorder=3)
ax.set_ylim(0.075, 0.115)
ax.set_ylabel("NDCG@10")
ax.set_title("单-mask 诊断\n(seed0/1 平均；黑点为 seed)")
ax.grid(axis="y", alpha=0.3)
for b, v in zip(bar2, [np.mean(b3), np.mean(b4)]):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.4f}", ha="center", fontsize=9)
fig.suptitle("修正后 B 组：标准模型与单-mask 诊断", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "direction_comparison.png", dpi=160)
plt.close(fig)

# ---------- attention diagnostics ----------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

# A1
ax = axes[0, 0]
m_labels = ["0", "1", "2", "3", "5", "8", "∞"]
m_avg = []
for key in ["a1_window_0", "a1_window_1", "a1_window_2", "a1_window_3", "a1_window_5", "a1_window_8", "bert_single_bi"]:
    m_avg.append((a0[key]["ndcg"] + a1[key]["ndcg"]) / 2)
ax.plot(range(len(m_labels)), m_avg, marker="o", color="#1f77b4", label="seed0/1 平均")
for si, vals in enumerate([[a0[k]["ndcg"] for k in ["a1_window_0", "a1_window_1", "a1_window_2", "a1_window_3", "a1_window_5", "a1_window_8", "bert_single_bi"]],
                           [a1[k]["ndcg"] for k in ["a1_window_0", "a1_window_1", "a1_window_2", "a1_window_3", "a1_window_5", "a1_window_8", "bert_single_bi"]]]):
    ax.plot(range(len(m_labels)), vals, marker=".", alpha=0.35, linewidth=1, label=f"seed{si}")
ax.set_xticks(range(len(m_labels)))
ax.set_xticklabels(m_labels)
ax.set_xlabel("M（mask 右侧保留的未来位置数）")
ax.set_ylabel("NDCG@10")
ax.set_title("A1：未来窗口 M（FullBERT，200 epoch）")
ax.set_ylim(0.075, 0.110)
ax.grid(alpha=0.25)
ax.legend(fontsize=7, loc="lower right")

# Lookahead
ax = axes[0, 1]
k_labels = ["0", "1", "2", "3", "5", "8", "∞"]
keys = ["k_0", "k_1", "k_2", "k_3", "k_5", "k_8", "k_inf"]
k_avg = [(l0[k]["ndcg"] + l1[k]["ndcg"]) / 2 for k in keys]
ax.plot(range(len(k_labels)), k_avg, marker="o", color="#2ca02c", label="seed0/1 平均")
for si, (dd, lab) in enumerate([(l0, "seed0"), (l1, "seed1")]):
    ax.plot(range(len(k_labels)), [dd[k]["ndcg"] for k in keys], marker=".", alpha=0.35,
            linewidth=1, label=lab)
ax.set_xticks(range(len(k_labels)))
ax.set_xticklabels(k_labels)
ax.set_xlabel("K（每个 query 可见的未来位置数）")
ax.set_ylabel("NDCG@10")
ax.set_title("Lookahead-K（FullBERT，200 epoch）")
ax.set_ylim(0.159, 0.171)
ax.grid(alpha=0.25)
ax.legend(fontsize=7, loc="lower right")

# C2
ax = axes[1, 0]
modes = ["bi", "causal", "future_masked", "shuffle"]
vals = [c[f"cloze_{m}"]["ndcg"] for m in modes]
bars = ax.bar(modes, vals, color=["#1f77b4", "#d62728", "#7f7f7f", "#ff7f0e"])
ax.set_ylabel("NDCG@10")
ax.set_title("C2：同一批单-mask 输入的 Cloze 对比")
ax.set_ylim(0, 0.21)
ax.grid(axis="y", alpha=0.25)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontsize=9)

# C1
ax = axes[1, 1]
layers = ["0", "1", "2"]
past = [c["attention"][l]["past"] for l in layers]
self_ = [c["attention"][l]["self"] for l in layers]
future = [c["attention"][l]["future"] for l in layers]
xx = np.arange(len(layers))
w = 0.25
ax.bar(xx - w, past, w, label="past", color="#4c72b0")
ax.bar(xx, self_, w, label="self", color="#dd8452")
ax.bar(xx + w, future, w, label="future", color="#55a868")
ax.set_xticks(xx)
ax.set_xticklabels([f"layer {l}" for l in layers])
ax.set_ylabel("attention mass")
ax.set_title("C1：mask 位置的 attention 分配")
ax.set_ylim(0, 0.6)
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=8, loc="upper right")

fig.suptitle("修正版 FullBERT 上的未来信息与注意力诊断", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "attention_diagnostics.png", dpi=160)
plt.close(fig)
print("saved direction_comparison.png and attention_diagnostics.png")
