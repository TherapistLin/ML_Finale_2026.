# 未来信息与负采样深化实验（A/C 组）

本目录对应夜间挂机实验，计划详情见 `docs/experiment_plan.md`。

## 当前状态（2026-12-17）

- A 组已完成（baseline / A1 / A2 / A3），结果见 `RESULTS.md` 与 `night_results.json`。
- A1 已完成 seed=1 复验：`a1_replication_seed1.json`；结论与 seed=0 一致（M=1 最优）。图：`a1_window_seeds.png`。
- 结果图：`a1_window.png`、`a1_window_seeds.png`、`sampling_compare.png`。
- baseline 模型：`night_models/bert_single_bi.pt`。
- C 组（C1 注意力分析、C2 Cloze 诊断、C3 mask 位置偏置、C4 future dropout）尚未运行。

## 文件

- `run_night_experiments.py`：统一入口，支持断点续跑，按 phase 运行：
  `baseline / diag / a1 / c3 / c4 / shuffle / softmax / sampling / all`
- `run_a1_replication.py`：A1 的多种子复验脚本（200 epoch；种子作为命令行参数）；
- `plot_a_group.py`：从 `night_results.json` 与 `a1_replication_seed1.json` 生成 A 组图；
- `night_cooc_w5.npy`：共现矩阵缓存（训练序列，窗口 5）；
- `RESULTS.md`：A 组结果表与观察；
- `night_results.json`：A 组（seed=0）增量结果；
- `a1_replication_seed1.json`：A1 seed=1 复验结果。

## 运行

```bash
# 项目根目录
python experiments/03_future_and_sampling/run_night_experiments.py all
```

结果增量写入 `night_results.json`，模型保存在 `night_models/`。
