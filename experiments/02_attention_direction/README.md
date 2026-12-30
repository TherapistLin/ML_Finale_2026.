# 注意力方向对照实验

> **2026-12-18 修正说明**：下方的旧 B 组（BERT4Rec-15%/单mask）和旧 Lookahead-K（15% mask）基于旧 BERT4Rec 实现（与 gSASRec 官方 FullBERT 不一致），已作废，仅留档。修正版见“2026-12-18 FullBERT 修正结果”。

## 2026-12-18 FullBERT 修正结果

官方 gSASRec 的 BERT4Rec baseline 是 HuggingFace FullBERT（hidden 128、2 heads、3 层、intermediate 128、dropout 0.2、GELU/Post-LN、MLM head、20% mask、每 epoch 最多 64 batch）。旧实现不匹配，已用 `lib/bert4rec_full_lib.py` 重写。

| 实验 | 设置 | NDCG@10 | 备注 |
|---|---|---:|---|
| FullBERT BERT4Rec | 20% mask，验证集早停 | **0.1592** | best val 0.1694@245，early stop 445 |
| gSASRec（B1） | 收敛复跑 | 0.1615 | 300 epoch，未早停 |
| SASRec-softmax（B5） | 收敛复跑 | 0.1653 | best 300，early stop 400 |
| B3 单-mask | FullBERT，200 epoch，max_batches=64 | 0.0969 / 0.1059 | seed0/1，A1 M=∞；平均 0.1014 |
| B4 单-mask+shuffle | FullBERT，200 epoch，max_batches=64 | 0.0887 / 0.0901 | seed0/1；平均 0.0894，低于 B3 |
| A1（修正版） | FullBERT，200 epoch，max_batches=64；full-batch 关键对照 | 无稳定 M=1 优势 | 详见 `experiments/03_future_and_sampling/RESULTS.md` |
| Lookahead-K（修正版 seed0/1 平均） | FullBERT，20% mask，200 epoch，max_batches=64 | K=0: **0.1682** | K=1 0.1635、K=2 0.1620、K=3 0.1649、K=5 0.1641、K=8 0.1650、K=∞ 0.1634；K=0 两 seed 均最优 |
| C 组（修正版） | FullBERT 标准模型上的 C1/C2 诊断 | 见 `C_RESULTS.md` | 未来顺序影响显著 |

- 旧“BERT4Rec 明显低于 gSASRec/SASRec-softmax”的结论是旧实现导致的；修正后三者在 0.159–0.165 之间。
- 旧 A1 “M=1 稳定最优”、旧 B4 “shuffle ≈ bidirectional”、旧 Lookahead-K “K=1 最优”均未复现。  
- K=0（因果注意力+Cloze）在 seed0、seed1 下均为最优；K=0 相比 K=∞ 的两 seed 平均提升约 +0.0048。旧“K=1 最优、局部未来窗口有用”的结论未复现。结果见 `lookahead_fullbert_results.json`、`lookahead_fullbert_results_seed1.json`。
- 注意：Lookahead-K 的 K∞ 是 fixed 200 epoch / `max_batches_per_epoch=64` 协议下的独立模型，与早停版 FullBERT（0.1592）不是同一模型；绝对数值不可直接混用，K 曲线应只做内部对比。

## 目的

在 BERT4Rec（双向 + Cloze）框架下比较“未来信息”的处理方式：

- `bidirectional`：双向注意力，未来可见；
- `shuffle`：未来可见但顺序打乱；
- `causal`：因果注意力，未来不可见（**诊断用**）；
- `bert4rec_15pct`：标准 BERT4Rec（15% mask）参考。

## 文件

- `run_attention_long.py`：正式脚本，单-mask 条件 200 epoch，15% mask 300 epoch；
- `attention_experiment_long.json`：正式结果（由此脚本生成）；
- `legacy/run_attention_100ep_legacy.py`：已弃用的 100 epoch 早期脚本，仅留档。

## B 组：统一 200 epoch（seed=0，旧实现，已作废）

文件：

- `run_b_group_200ep.py`：B 组统一 200 epoch 脚本；
- `b_group_200ep_results.json`：结果；
- `b_group_models/`：保存的模型（gSASRec、BERT4Rec-15%、shuffle；单-mask baseline 模型在 `experiments/03_future_and_sampling/night_models/`）。

| 编号 | 模型 | 训练/结构 | NDCG@10 | Recall@10 | MRR@10 | 来源 |
|---|---|---|---|---|---|---|
| B1 | gSASRec | 单向 Next-Item，gBCE(t=0.75,k=256) | **0.1564** | 0.2738 | 0.1205 | 新跑（24.5 min） |
| B2 | BERT4Rec-15% | 双向 Cloze(15% mask)，softmax | 0.1265 | 0.2358 | 0.0935 | 新跑（11.9 min） |
| B3 | BERT4Rec-单mask | 双向 Cloze(单 mask)，softmax | 0.0720 | 0.1437 | 0.0505 | 复用 A 组 baseline（seed=0，200 epoch） |
| B4 | BERT4Rec-shuffle | 双向 Cloze(单 mask)+shuffle future | 0.0715 | 0.1404 | 0.0508 | 新跑（5.0 min） |
| B5 | SASRec-softmax | 单向 Next-Item，全目录 softmax（无负采样） | **0.1601** | 0.2811 | 0.1233 | 新跑（9.3 min） |

**要点**：
- 统一 200 epoch、seed=0 后，`SASRec-softmax 0.1601 > gSASRec 0.1564 > BERT4Rec-15% 0.1265 >> 单-mask BERT4Rec 0.0720 ≈ shuffle 0.0715`。
- shuffle 与单-mask 双向（0.0715 vs 0.0720）几乎无差别，继续支持“未来顺序本身不重要”的结论。
- 标准 BERT4Rec 是 **15% mask Cloze**；单-mask 版本是为了让“<MASK> 右侧”定义清晰而使用的诊断变体，不是标准 BERT4Rec。

## Lookahead-K（旧实现，已作废）

文件：`run_lookahead_bert4rec.py`、`lookahead_bert4rec_results.json`、`lookahead_models/`。  
K 表示每个 query 最多看到的未来位置数；K=0 为因果，K=∞ 为完整双向（复用 B2）。

| K | 0 | 1 | 2 | 3 | 5 | 8 | ∞ |
|---|---|---|---|---|---|---|---|
| NDCG@10 | 0.1254 | **0.1332** | 0.1319 | 0.1328 | 0.1309 | 0.1261 | 0.1265 |

**要点**：
- K=1 最优；K=1–5 都高于完整双向 K=∞（0.1265），K=1 提升约 5.2%。
- 这与 A1 单-mask 下 M=1 最优的结果方向一致，支持“局部未来窗口”的思路。
- 仍是单 seed 结果，且绝对性能低于 gSASRec/SASRec-softmax；需要在 BERT4Rec 收敛/修正后进一步验证。
- B 组验证集早停（收敛）复跑脚本：`run_b_convergence.py`。

## 重要说明

按已确认协议，单向模型应使用 **Next-Item 训练**。因此：

- `causal` 是“因果注意力，但训练仍是单-mask Cloze”的诊断条件；
- **不能**把 `causal` 的 0.0581 当作协议内的单向 Next-Item 基线；
- 协议内的单向基线应使用 `experiments/01_reproduction/results_full.json` 中的 SASRec / gSASRec。

另外，`shuffle` 与单-mask 双向模型的配对才公平（0.0676 vs 0.0683）；不要直接拿单-mask `shuffle` 对比 15% mask 的 `bert4rec_15pct`。
