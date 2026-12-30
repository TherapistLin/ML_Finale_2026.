# -*- coding: utf-8 -*-
"""
把 MovieLens-1M 处理成 ReChorus 的 Top-K 推荐数据格式。

预处理与 gSASRec 论文一致:
  - 隐式反馈 (保留所有评分, 不设阈值)
  - 只移除交互数 < 5 的 item (保留所有 user)
  - 标准 leave-one-out: 每个用户最后一个交互 -> test, 倒数第二个 -> dev, 其余 -> train

输出 (制表符分隔, id 从 1 开始):
  data/ML1M/train.csv : user_id \t item_id \t time
  data/ML1M/dev.csv   : user_id \t item_id \t time
  data/ML1M/test.csv  : user_id \t item_id \t time
"""
from collections import defaultdict
from pathlib import Path
import pandas as pd

RAW = Path(r"D:\College\Phase_5\ML_Experiment\ML_Finale\data\ml-1m\ratings.dat")
OUT = Path(r"D:\College\Phase_5\ML_Experiment\ML_Finale\reference\ReChorus\data\ML1M")
OUT.mkdir(parents=True, exist_ok=True)

# 1. 读取原始评分 (UserID::MovieID::Rating::Timestamp)
rows = []
with open(RAW, encoding="utf-8", errors="ignore") as f:
    for line in f:
        uid, iid, rating, ts = line.strip().split("::")
        rows.append((int(uid), int(iid), int(ts)))

print("total interactions:", len(rows))

# 2. 移除交互数 < 5 的 item (保留所有 user)
item_freq = defaultdict(int)
for _, iid, _ in rows:
    item_freq[iid] += 1
keep_items = {i for i, c in item_freq.items() if c >= 5}
rows = [(u, i, t) for u, i, t in rows if i in keep_items]
print("after item<5 filter:", len(rows), "interactions,", len(keep_items), "items")

# 3. 重新映射 user_id / item_id 到 1..N
users = sorted({u for u, _, _ in rows})
items = sorted({i for _, i, _ in rows})
u2id = {u: k + 1 for k, u in enumerate(users)}
i2id = {i: k + 1 for k, i in enumerate(items)}
print("users:", len(users), "items:", len(items))

# 4. 按 (user, time) 排序, 得到每个用户的时序序列
user_seq = defaultdict(list)
for u, i, t in rows:
    user_seq[u].append((t, i))
train_rows, dev_rows, test_rows = [], [], []
for u, seq in user_seq.items():
    seq.sort()  # 按 time 升序 (稳定)
    seq = [(u, i2id[i], t) for t, i in seq]
    if len(seq) < 3:  # 交互太少则全部放 train (极端情况)
        train_rows.extend(seq)
        continue
    *rest, dev, test = seq
    train_rows.extend(rest)
    dev_rows.append(dev)
    test_rows.append(test)

# 5. 写 CSV
for name, data in [("train", train_rows), ("dev", dev_rows), ("test", test_rows)]:
    df = pd.DataFrame(data, columns=["user_id", "item_id", "time"])
    df = df.sort_values(["user_id", "time"]).reset_index(drop=True)
    df.to_csv(OUT / f"{name}.csv", sep="\t", index=False, header=True)
    print(f"{name}.csv: {len(df)} rows")

print("DONE ->", OUT)
