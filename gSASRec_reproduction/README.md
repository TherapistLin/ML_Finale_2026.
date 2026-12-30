# 优先级 1：gSASRec 论文复现

复现论文：**gSASRec: Reducing Overconfidence in Sequential Recommendation Trained with Negative Sampling**（Petrov & Macdonald, ACM RecSys 2023）。

## 内容概览

本文件夹包含 gSASRec 论文的复现代码与图表：

```
code/
├── gSASRec_ReChorus.py        # ReChorus 框架内的 gSASRec 模型 (SASRec 主干 + gBCE 损失)
├── run_rechorus.py            # ReChorus 上复现 SASRec(BPR/BCE) vs gSASRec 的脚本
├── prepare_rechorus_ml1m.py   # 把 MovieLens-1M 处理成 ReChorus 数据格式
├── gsasrec_lib.py             # 从零实现的 SASRec + gBCE 损失 + 训练/评测 (教学版)
├── bert4rec_lib.py            # 从零实现的 BERT4Rec (用于三方对比)
└── train_full.py              # 从零训练 SASRec / gSASRec 的完整脚本

figures/
├── fig1_overconfidence.png    # 复现论文 Figure 1: 过度自信现象
├── main_results.png           # 主结果: SASRec < BERT4Rec ≈ gSASRec
├── ablation_k.png             # 消融: 负样本数 k 的影响 (6 个点)
└── ablation_t.png             # 消融: 校准参数 t 的影响 (5 个点)
```

## 复现结果（MovieLens-1M，全量排序）

| 模型 | 损失 | 负样本 | NDCG@10 | Recall@10 |
|---|---|---|---|---|
| SASRec | BCE | 1 | 0.0983 | 0.1983 |
| BERT4Rec | Softmax(FullBERT, 20% mask) | 无 | 0.1592 | 0.2882 |
| gSASRec | gBCE | 256 | 0.1615 | 0.2815 |

> 注：BERT4Rec 使用 gSASRec 官方 FullBERT 配置，gSASRec 为验证集早停后的结果，SASRec 为从零复现结果。完整结果与实验说明以最终报告和 `experiments/` 为准。

ReChorus 框架内：SASRec(BCE) NDCG@10=0.1207，gSASRec(gBCE,256) NDCG@10=**0.1791**。

## 核心方法

gSASRec = SASRec 主干 + **gBCE 损失** + **更多负样本 (k=256)**。

gBCE（广义二值交叉熵）用广义 sigmoid $\sigma^\beta(s)$，其中
$\beta = 1 - t(1-\alpha)$，$\alpha = \frac{k}{N-1}$：

$$
\mathcal{L}_{gBCE} = -\frac{1}{k+1}\Big(\beta\log\sigma(s_{i^+}) + \sum_{i\in I_k^-}\log(1-\sigma(s_i))\Big)
$$

- $t=0 \Rightarrow \beta=1$：退化为标准 BCE（即原版 SASRec）；
- $t=1 \Rightarrow \beta=\alpha$：完全校准。

## 运行方式

```bash
# ReChorus 复现 (需先 clone ReChorus 并放入 gSASRec.py)
cd reference/ReChorus/src
python main.py --model_name gSASRec --dataset ML1M --path ../data/ --gpu 0 \
  --num_neg 256 --gbce_t 0.75 --test_all 1 --num_workers 0

# 从零复现
python train_full.py 80
```
