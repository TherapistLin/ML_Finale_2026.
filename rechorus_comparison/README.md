# 优先级 3：ReChorus 框架内序列推荐算法对比

作业要求第 ④ 条：与框架中**同类别算法（≥2 个）**，在框架提供的**数据集（≥2 个）**上进行实验对比。

## 内容概览

```
code/
├── run_rechorus_extra.py      # 批量跑 3 个算法 × 2 个数据集的脚本
└── gSASRec_ReChorus.py        # (参照) 复现的 gSASRec 模型

figures/
└── algorithms_comparison.png  # 3 算法 × 2 数据集 NDCG@10 对比柱状图
```

## 对比算法（同类别：序列推荐）

| 算法 | 类型 | 出处 |
|---|---|---|
| GRU4Rec | RNN | Hidasi et al., ICLR 2016 |
| NARM | RNN + 注意力 | Li et al., CIKM 2017 |
| Caser | CNN | Tang & Wang, WSDM 2018 |

（参照基准：SASRec、gSASRec，均为 Transformer 类序列推荐模型）

## 数据集（2 个）

1. **MovieLens-1M**（自备，999K 交互 / 6040 用户 / 3416 item）
2. **Grocery_and_Gourmet_Food**（ReChorus 内置 Amazon 数据集，122K 交互）

## 结果（全量排序 NDCG@10 / HR@10）

| 算法@数据集 | NDCG@10 | HR@10 |
|---|---|---|
| GRU4Rec@Grocery | 0.0112 | 0.0236 |
| GRU4Rec@ML1M | 0.0941 | 0.1793 |
| NARM@Grocery | 0.0150 | 0.0299 |
| NARM@ML1M | 0.0957 | 0.1851 |
| Caser@Grocery | 0.0094 | 0.0199 |
| Caser@ML1M | 0.0932 | 0.1815 |

结论：三个经典基线在 MovieLens-1M 上 NDCG@10 ≈ 0.09~0.10，明显低于复现的 gSASRec(0.1791) 和 SASRec(BCE, 0.1207)，说明 Transformer 类模型（SASRec/gSASRec）显著优于 RNN/CNN 类基线。

## 运行方式

```bash
cd reference/ReChorus/src
# 示例: GRU4Rec 在 Grocery 上
python main.py --model_name GRU4Rec --dataset Grocery_and_Gourmet_Food --path ../data/ --gpu 0 --test_all 1 --num_workers 0
```
