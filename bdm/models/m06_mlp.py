"""模型 6/11：DNN (MLP)——多层感知机。

论文 Eq.(10)：
    y(t) - y(t-1) = f(y(t-1), ..., y(t-d)) + e(t)，f 由全连接网络逼近

一句话：把"过去 d 个时间点的全部脑区信号"摊成一个长向量，塞进几层全连接，
让它自己学出下一步的变化量。不写任何生理假设，纯黑箱。

结构（与论文一致）：输入层 -> D 个 [全连接 + BatchNorm + ReLU + Dropout(0.5)]
-> 输出层。论文 fMRI 取 d=1、6 层、宽 2；iEEG 取 d=6、4 层、宽 26。
这里默认取较小的规模，方便在本机几秒内训完。

它的弱点在论文里被讲得很透：没有时序结构，d 个滞后只是当成无序特征，
所以要么 d 很大把参数撑爆，要么 d 很小抓不到长程依赖。
"""

from __future__ import annotations

import torch.nn as nn

from ._nn_base import LaggedNN


class MLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, depth: int = 2, width: int = 32,
                 dropout: float = 0.5) -> None:
        super().__init__()
        layers = []
        prev = n_in
        for _ in range(depth):
            layers += [
                nn.Linear(prev, width),
                nn.BatchNorm1d(width),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = width
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DNNMLP(LaggedNN):
    key = "mlp"
    ppt_label = "DNN (MLP)"

    def __init__(self, d: int = 2, depth: int = 2, width: int = 32,
                 dropout: float = 0.2, epochs: int = 500, lr: float = 5e-3,
                 weight_decay: float = 1e-5, patience: int = 80,
                 seed: int = 0) -> None:
        super().__init__(d=d, epochs=epochs, lr=lr, weight_decay=weight_decay,
                         patience=patience, seed=seed)
        self.depth = depth
        self.width = width
        self.dropout = dropout

    def build_net(self, n: int) -> nn.Module:
        return MLP(n * self.d, n, depth=self.depth, width=self.width,
                   dropout=self.dropout)
