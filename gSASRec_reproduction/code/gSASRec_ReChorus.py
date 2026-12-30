# -*- coding: UTF-8 -*-
""" gSASRec

Reference:
	"gSASRec: Reducing Overconfidence in Sequential Recommendation Trained with Negative Sampling"
	Petrov & Macdonald, RecSys'2023.

实现说明:
	架构与 ReChorus 自带的 SASRec 完全一致 (复用 SASRecBase), 只在损失函数上做替换:
	- t=0, num_neg=1  => 等价于原版 SASRec (BCE + 1 个负样本)
	- t=0.75, num_neg=256 => gSASRec (gBCE + 256 个负样本)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.BaseModel import SequentialModel
from models.sequential.SASRec import SASRecBase


class gSASRec(SequentialModel, SASRecBase):
	reader = 'SeqReader'
	runner = 'BaseRunner'
	extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'num_neg', 'gbce_t']

	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--gbce_t', type=float, default=0.75,
							help='Calibration parameter t for gBCE loss (t=0 -> standard BCE).')
		parser = SASRecBase.parse_model_args(parser)
		return SequentialModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		SequentialModel.__init__(self, args, corpus)
		self._base_init(args, corpus)
		self.gbce_t = args.gbce_t

	def forward(self, feed_dict):
		out_dict = SASRecBase.forward(self, feed_dict)
		return {'prediction': out_dict['prediction']}

	def loss(self, out_dict):
		"""
		gBCE 损失: L = -1/(k+1) [ log(sigma^beta(s+)) + sum_{neg} log(1-sigma(s-)) ]
		其中 beta = alpha * (t*(1-1/alpha) + 1/alpha), alpha = k/(N-1), N 为目录大小。
		实现上把正样本分数变换 gamma(s+) = log(1/(sigma^{-beta}(s+)-1)) 后套标准 BCE。
		"""
		predictions = out_dict['prediction']            # [batch, 1 + num_neg], 第 0 列为正样本
		pos_logits = predictions[:, 0:1]
		neg_logits = predictions[:, 1:]

		k = self.num_neg
		N = self.item_num - 1                           # 实际 item 数 (id 从 1 开始)
		t = self.gbce_t
		alpha = k / (N - 1)
		beta = alpha * ((1.0 - 1.0 / alpha) * t + 1.0 / alpha)

		# 正样本分数变换, 提高数值稳定性
		eps = 1e-10
		p = torch.clamp(torch.sigmoid(pos_logits.double()), eps, 1.0 - eps)
		p_adj = torch.clamp(p.pow(-beta), 1.0 + eps, torch.finfo(torch.float64).max)
		to_log = torch.clamp(1.0 / (p_adj - 1.0), eps, torch.finfo(torch.float64).max)
		pos_transformed = to_log.log().float()

		all_logits = torch.cat([pos_transformed, neg_logits], dim=1)
		gt = torch.zeros_like(all_logits)
		gt[:, 0] = 1.0
		loss = F.binary_cross_entropy_with_logits(all_logits, gt, reduction='mean')
		return loss
