# gSASRec 论文复现 —— ReChorus 框架版结果

## 实验设置

- **框架**: ReChorus 2.0（清华 THUIR，[github.com/THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus)）
- **数据集**: MovieLens-1M（预处理与论文一致：6040 用户 / 3416 item / 999611 交互）
- **评测**: 全量排序（test_all=1，不采样），指标 NDCG@K / HR@K（HR@K = Recall@K）
- **模型配置**: emb_size=64, num_layers=1, num_heads=1, history_max=50, dropout=0.2, batch=512, lr=1e-3
- **训练**: 10 epoch（早停 5），GPU RTX 4060

## 结果对比

| 模型 | 损失 | 负样本 | t | NDCG@10 | HR@10 | HR@1 |
|---|---|---|---|---|---|---|
| SASRec | BPR | 1 | - | 0.1137 | 0.2131 | 0.0411 |
| SASRec | BCE | 1 | 0 | 0.1207 | 0.2245 | 0.0457 |
| **gSASRec** | **gBCE** | **256** | **0.75** | **0.1791** | **0.3040** | **0.0833** |

gSASRec 相对 SASRec(BCE) 的提升：
- NDCG@10: 0.1207 → 0.1791（**+48%**）
- HR@10: 0.2245 → 0.3040（**+35%**）
- HR@1: 0.0457 → 0.0833（**+82%**）

## 与论文报告值对照

| 模型 | 来源 | NDCG@10 | Recall@10 | Recall@1 |
|---|---|---|---|---|
| SASRec(BCE) | 论文 | 0.1259 | 0.2392 | 0.0442 |
| SASRec(BCE) | 本复现 | 0.1207 | 0.2245 | 0.0457 |
| gSASRec | 论文 | 0.1726 | 0.3003 | 0.0754 |
| gSASRec | 本复现 | 0.1791 | 0.3040 | 0.0833 |

> 本复现结果与论文报告值高度吻合（差距在 1~3 个百分点内），
> 且方向完全一致：gSASRec（更多负样本 + gBCE）显著优于 SASRec。

## 说明

1. **BERT4Rec 不在 ReChorus 2.0 中**（`src/models/sequential/` 只有 SASRec、Caser、GRU4Rec、NARM 等），
   且 BERT4Rec 的"完形填空 + 全目录 softmax（无负采样）"训练范式与 ReChorus 的
   "正样本 + k 个负样本"排序训练循环不兼容，故本复现以 SASRec 作为基线（论文的核心对比正是 SASRec vs gSASRec）。
2. **实现**: 新增 `reference/ReChorus/src/models/sequential/gSASRec.py`，
   复用 ReChorus 的 SASRec 架构，仅替换损失为 gBCE（`--gbce_t` 控制 t，`--num_neg` 控制负样本数）。
3. **一个坑**: num_neg=256 时负样本数组约 2GB，ReChorus 多进程 DataLoader（num_workers=5）
   在 pickle 时崩溃，需 `--num_workers 0` 单进程加载。
4. **数据**: `reference/ReChorus/data/ML1M/`，由 `prepare_rechorus_ml1m.py` 生成。

## 复现命令

```bash
cd reference/ReChorus/src
python main.py --model_name gSASRec --dataset ML1M --path ../data/ --gpu 0 \
  --emb_size 64 --num_layers 1 --num_heads 1 --history_max 50 --dropout 0.2 \
  --batch_size 512 --eval_batch_size 512 --lr 0.001 --epoch 10 --early_stop 5 \
  --test_all 1 --topk 1,5,10 --metric NDCG,HR --num_neg 256 --gbce_t 0.75 --num_workers 0
```
