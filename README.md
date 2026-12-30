# gSASRec 论文复现与单向/双向注意力扩展实验（代码）

本目录包含本项目可复现的源代码、实验脚本与结果文件。最终报告位于上级目录的
[`report/报告_final.pdf`](../report/报告_final.pdf)。

## 目录结构

- `lib/`：核心实现
  - `gsasrec_lib.py`：SASRec / gBCE / 训练与评测
  - `bert4rec_lib.py`：BERT4Rec 变体与单/多 mask Cloze
  - `bert4rec_full_lib.py`：gSASRec 官方 FullBERT 风格的 BERT4Rec 实现
  - `night_lib.py`：未来信息、负采样策略、注意力统计等工具
- `experiments/`：
  - `01_reproduction/`：从零 SASRec/gSASRec 主复现
  - `02_attention_direction/`：注意力方向、B 组、Lookahead-K、FullBERT 实验
  - `03_future_and_sampling/`：A 组未来窗口、A2/A3 负采样、C 组诊断
  - `04_ablation/`：ReChorus 中 k / t 消融
  - `05_rechorus_framework/`：ReChorus 复现与 GRU4Rec/NARM/Caser 对比
  - `07_report_figures/`：报告图片生成脚本
- `docs/`：单向/双向注意力结论整理
- `priority1_gSASRec_reproduction/`、`priority3_rechorus_comparison/`：交付物快照
- `notebook/`：自包含复现 notebook（补充材料，最终数值以报告和本代码库结果文件为准）

## 环境

- Python 3.10+；本项目在 Python 3.13、PyTorch 2.7、NVIDIA RTX 4060 Laptop GPU 上运行。
- 安装依赖：

```bash
pip install -r requirements.txt
```

## 数据与第三方仓库

由于体积较大，本提交包未包含 `reference/` 下的第三方框架/数据集和 `data/` 原始数据。
运行前需要准备：

1. `reference/ReChorus/`：从 ReChorus 官方仓库获取，并准备
   `reference/ReChorus/data/ML1M/` 与
   `reference/ReChorus/data/Grocery_and_Gourmet_Food/`；
   ML1M 可用 `experiments/05_rechorus_framework/prepare_rechorus_ml1m.py` 从
   `data/ml-1m/ratings.dat` 生成。
2. `reference/gSASRec-pytorch/datasets/ml1m/`：gSASRec 官方预处理的 MovieLens-1M
   （包含 `train/input.txt`、`val/`、`test/`），供 `lib/night_lib.py` 使用。

## 主要运行入口（项目根目录）

```bash
# ReChorus 主复现：SASRec(BPR/BCE) vs gSASRec
python experiments/05_rechorus_framework/run_rechorus.py

# 框架内 GRU4Rec / NARM / Caser 两数据集对比
python experiments/05_rechorus_framework/run_rechorus_extra.py

# k / t 消融
python experiments/04_ablation/run_ablation.py

# 从零主复现（早期 80 epoch 版本）
python experiments/01_reproduction/train_full.py 80

# BERT4Rec（FullBERT）+ B 组相关实验
python experiments/02_attention_direction/run_bert4rec_full.py
python experiments/02_attention_direction/run_b4_fullbert.py
python experiments/02_attention_direction/run_b4_fullbert_seed1.py

# A1 未来窗口（FullBERT）
python experiments/03_future_and_sampling/run_a1_fullbert.py 0
python experiments/03_future_and_sampling/run_a1_fullbert.py 1
python experiments/03_future_and_sampling/run_a1_fullbert_fullbatch.py 0 1

# Lookahead-K（FullBERT）
python experiments/02_attention_direction/run_lookahead_fullbert.py
python experiments/02_attention_direction/run_lookahead_fullbert_seed1.py

# C1/C2 注意力诊断
python experiments/03_future_and_sampling/run_c_fullbert.py

# 重新生成报告图
python experiments/07_report_figures/plot_existing.py
python experiments/07_report_figures/plot_attention_final.py
```

> ReChorus 相关脚本的 `main.py` 路径和数据集路径均按 `reference/ReChorus/` 组织；
> `run_rechorus.py` / `run_rechorus_extra.py` / `run_ablation.py` 使用当前 Python 解释器启动子进程。

## 结果文件索引

- ReChorus 主结果：`experiments/05_rechorus_framework/rechorus_results.md`
- 框架内算法对比：`experiments/05_rechorus_framework/rechorus_extra_results.txt`
- k / t 消融：`priority1_gSASRec_reproduction/ablation_results.json`、`experiments/07_report_figures/`
- BERT4Rec：`experiments/02_attention_direction/bert4rec_full_results.json`
- Lookahead：`experiments/02_attention_direction/lookahead_fullbert_results.json`、`lookahead_fullbert_results_seed1.json`
- B4：`experiments/02_attention_direction/b4_fullbert_results.json`、`b4_fullbert_results_seed1.json`
- A1：`experiments/03_future_and_sampling/a1_fullbert_seed0.json`、`a1_fullbert_seed1.json`、`a1_fullbert_fullbatch.json`
- C 组诊断：`experiments/03_future_and_sampling/c_fullbert_results.json`

## 实现说明

BERT4Rec 按 gSASRec 官方 FullBERT 配置实现，A1、Lookahead、B4 与 C 组结果均基于该实现。
单向/双向注意力结论见：

- `docs/unidirectional_bidirectional_conclusion.md`
- 最终报告 `../report/报告_final.pdf`
