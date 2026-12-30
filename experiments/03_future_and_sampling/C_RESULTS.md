# C 组诊断结果（FullBERT 修正版）

## 设置

- 模型：修正后的标准 FullBERT BERT4Rec checkpoint（20% multi-mask 训练；
  test Next-Item NDCG@10=0.1592）。
- 诊断输入：测试集历史，每条历史随机取 3 个单 mask 位置（`seed=123`）。
- C1：统计 mask 位置对左侧 / 自身 / 右侧的 attention 质量。
- C2：同一批 mask，对比 `bi` / `causal` / `future_masked` / `shuffle` 四种前向的
  Cloze 预测指标。
- 文件：`run_c_fullbert.py`、`c_fullbert_results.json`。

> 注意：C 组是 Cloze 评估，不是 Next-Item 测试，不能与 B 组的 NDCG@10 直接比较；
> 模型在 20% multi-mask 下训练，单 mask 只是诊断输入。

## C2：未来内容 vs 未来顺序

| 前向模式 | NDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| bi（内容+顺序） | **0.1823** | 0.3440 | 0.1334 |
| causal（无未来） | 0.1125 | 0.2308 | 0.0770 |
| future_masked（无未来） | 0.1144 | 0.2338 | 0.0786 |
| shuffle（有内容、顺序打乱） | 0.1208 | 0.2414 | 0.0846 |

- 去掉未来（future_masked/causal 对比 bi）带来很大损失；
- 保留未来内容但打乱顺序（shuffle vs bi）也带来很大损失：NDCG 0.1208 vs 0.1823；
- 在这个修正后的 FullBERT 模型上，**未来顺序并不是可忽略的**，与旧实现下
  “future content >> future order”的结论相反。

## C1：mask 位置的 attention 分配

（数值为 mask 位置 attention 行在左侧/自身/右侧的平均质量；三层）

| 层 | past | self | future | future 平均距离 | 未来 1 步 | 未来 1-5 步 | 未来 1-10 步 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.4749 | 0.0266 | 0.4985 | 8.92 | 0.1054 | 0.3348 | 0.4147 |
| 1 | 0.4985 | 0.0169 | 0.4846 | 3.27 | 0.1857 | 0.4374 | 0.4689 |
| 2 | 0.5378 | 0.0183 | 0.4440 | 19.90 | 0.0748 | 0.2101 | 0.2747 |

- 修正后的 BERT4Rec 对未来的 attention 占比很高（约 44%–50%）；
- 中间层主要关注较近的未来（平均距离约 3.3），首层和末层的未来距离分布更分散。

## 结果含义

在修正后的 FullBERT BERT4Rec 中，未来信息（尤其是未来顺序）对 Cloze 行为重要，
旧实现中“打乱未来几乎不影响”的结果不能继续作为结论。后续若要做“局部未来窗口”
或“内容/顺序分解”的方法设计，需要以修正版模型和更多 seed 重新验证。
