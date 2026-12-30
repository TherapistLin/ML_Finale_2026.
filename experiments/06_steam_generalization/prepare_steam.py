# -*- coding: utf-8 -*-
"""把 SASRec 仓库的 Steam.txt 处理成 gSASRec-pytorch 相同的数据格式 (供从零框架使用)。

格式: 每行 "user_id item_id", 已按用户时间排序。
预处理: 移除交互数 <5 的 item (与 gSASRec 论文一致), 重映射 id, leave-one-out 划分。
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "reference" / "SASRec" / "data" / "Steam.txt"
OUT = ROOT / "reference" / "gSASRec-pytorch" / "datasets" / "steam"

# 1. 读取
user_items = defaultdict(list)
item_freq = defaultdict(int)
with open(SRC, encoding="utf-8", errors="ignore") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) != 2:
            continue
        u, i = int(parts[0]), int(parts[1])
        user_items[u].append(i)
        item_freq[i] += 1

# 1.5 子采样用户 (泛化实验用, 控制训练时间; seed 固定)
SUB_USERS = 40000
rng = np.random.RandomState(42)
all_users = list(user_items.keys())
if len(all_users) > SUB_USERS:
    keep_users = set(rng.choice(all_users, SUB_USERS, replace=False))
    user_items = {u: user_items[u] for u in keep_users}
    # 重新统计 item_freq
    item_freq = defaultdict(int)
    for seq in user_items.values():
        for i in seq:
            item_freq[i] += 1

# 2. 移除交互数 <5 的 item
keep = {i for i, c in item_freq.items() if c >= 5}
total = 0
for u in list(user_items.keys()):
    seq = [i for i in user_items[u] if i in keep]
    if not seq:
        del user_items[u]
    else:
        user_items[u] = seq
        total += len(seq)

# 2.5 移除交互数 <5 的用户 (避免 leave-one-out 后出现空序列)
user_items = {u: seq for u, seq in user_items.items() if len(seq) >= 5}
total = sum(len(s) for s in user_items.values())

# 3. 重映射 id 到 1..N
users = sorted(user_items.keys())
items = sorted({i for seq in user_items.values() for i in seq})
u2id = {u: k + 1 for k, u in enumerate(users)}
i2id = {i: k + 1 for k, i in enumerate(items)}
for u in users:
    user_items[u] = [i2id[i] for i in user_items[u]]

print(f"users={len(users)} items={len(items)} interactions={total}")

# 4. leave-one-out 划分 (与 gSASRec-pytorch 一致: 512 个 val 用户)
rng = np.random.RandomState(42)
val_users = set(rng.choice(len(users), 512, replace=False))
val_user_ids = {users[k] for k in val_users}

train_seq, val_in, val_gt, test_in, test_gt = [], [], [], [], []
for u in users:
    seq = user_items[u]
    if u in val_user_ids:
        train_seq.append(seq[:-3])
        val_in.append(seq[:-2]); val_gt.append(seq[-2])
        test_in.append(seq[:-1]); test_gt.append(seq[-1])
    else:
        train_seq.append(seq[:-2])
        test_in.append(seq[:-1]); test_gt.append(seq[-1])

# 5. 写文件 (gSASRec-pytorch 相同格式)
for sub in ["train", "val", "test"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

def write_seqs(path, seqs):
    with open(path, "w", encoding="utf-8") as f:
        for s in seqs:
            f.write(" ".join(map(str, s)) + "\n")

def write_gt(path, gts):
    with open(path, "w", encoding="utf-8") as f:
        for g in gts:
            f.write(str(g) + "\n")

write_seqs(OUT / "train" / "input.txt", train_seq)
write_seqs(OUT / "val" / "input.txt", val_in)
write_gt(OUT / "val" / "output.txt", val_gt)
write_seqs(OUT / "test" / "input.txt", test_in)
write_gt(OUT / "test" / "output.txt", test_gt)

stats = {"num_users": len(users), "num_items": len(items), "num_interactions": total}
(OUT / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
print("DONE ->", OUT, stats)
