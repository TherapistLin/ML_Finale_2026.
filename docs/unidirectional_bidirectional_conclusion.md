# 单向与双向注意力对比：实验结论整理

> 除特别注明外均为 MovieLens-1M 全量排序 NDCG@10。

## 一、可直接使用的结论

1. **在 gSASRec 论文约定的对比口径下，当前实验没有发现双向注意力显著优于单向注意力的证据。**
   gSASRec（单向 Next-Item，gBCE）0.1615、SASRec-softmax（单向 Next-Item，全目录 softmax）0.1653、BERT4Rec（双向 Cloze，20% mask）0.1592，三者接近。

2. **这一对比不能严格隔离注意力方向。**
   单向模型使用 Next-Item 训练，BERT4Rec 使用 Cloze 训练，损失函数、负采样方式与训练任务均不同；因此只能说在论文协议和本文设置下“方向不是主要差异来源”，不能说“双向注意力完全无效”。

3. **BERT4Rec 确实使用未来信息，且未来顺序不可忽略。**
   C1 显示 mask 位置对未来的注意力质量约 44%–50%；C2 中完整双向（bi）NDCG=0.1823，打乱未来顺序（shuffle）降至 0.1208；单-mask 下 shuffle 也在两个 seed 均低于双向。

4. **K=0（因果注意力 + Cloze）在两个 seed 下略优，值得进一步验证。**
   Lookahead-K 两 seed 平均 K=0 为 0.1682，K=∞ 为 0.1634；但 K=0 仍属于 Cloze 训练，不是协议内的单向 Next-Item 基线；该现象提示注意力方向与训练任务可能相互作用。

## 二、主要实验依据

### 1. 标准模型对比（B 组）

| 模型 | 训练/结构 | NDCG@10 |
|---|---|---:|
| B1 gSASRec | 单向 Next-Item，gBCE | 0.1615 |
| B5 SASRec-softmax | 单向 Next-Item，全目录 softmax | 0.1653 |
| B2 BERT4Rec | 双向 Cloze，FullBERT 20% mask | 0.1592 |

- 三者采用各自收敛/早停协议；B1 在 300 epoch 时仍未早停，B2 的早停验证最佳为 0.1694@245、测试为 0.1592。

### 2. 单-mask 诊断

| 模型 | seed=0 | seed=1 | 平均 |
|---|---:|---:|---:|
| B3 单-mask 双向 | 0.0969 | 0.1059 | 0.1014 |
| B4 单-mask + shuffle | 0.0887 | 0.0901 | 0.0894 |

两个 seed 下 shuffle 都低于双向，说明未来顺序对单-mask 诊断有影响。B3/B4 使用 FullBERT、200 epoch、`max_batches_per_epoch=64`。

### 3. A1 未来窗口

| 设置 | M=1 | M=∞ |
|---|---:|---:|
| max64，seed=0 | 0.0998 | 0.0969 |
| max64，seed=1 | 0.1005 | 0.1059 |
| full-batch，seed=0 | 0.1113 | 0.1128 |
| full-batch，seed=1 | 0.1084 | 0.1088 |

- M=1 只在 max64/seed0 中略高，其他设置均不优于 M=∞；没有稳定优势。

### 4. Lookahead-K（两个 seed 平均）

| K | 0 | 1 | 2 | 3 | 5 | 8 | ∞ |
|---|---:|---:|---:|---:|---:|---:|---:|
| NDCG@10 | **0.1682** | 0.1635 | 0.1620 | 0.1649 | 0.1641 | 0.1650 | 0.1634 |

- K=0 两个 seed 均为最优。
- 该曲线是 fixed 200 epoch 的内部协议；K∞ 与早停版 FullBERT（0.1592）不是同一模型，不能混比。

### 5. C1/C2 诊断

- C1：mask 位置的未来 attention 质量约 44%–50%；中间层对近未来依赖更强（平均距离约 3.27）。
- C2（Cloze 诊断，非 Next-Item）：bi 0.1823、shuffle 0.1208、future_masked 0.1144、causal 0.1125。未来内容与未来顺序均影响明显。

## 三、后续建议

- 在相同训练任务下（两边都用 Next-Item，或两边都用 Cloze）对单向/双向注意力做严格控制。
- 追加 K=0/K=∞ 及 C2 的 seed，检验因果注意力 + Cloze 的现象是否稳定。
- 统一 B1/B2/B3/B4 的训练预算后重新汇总 B 组。
- 用 FullBERT BERT4Rec 重跑 Steam 泛化实验。
