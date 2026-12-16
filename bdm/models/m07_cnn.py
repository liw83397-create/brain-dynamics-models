"""模型 7/11：DNN (CNN)——一维时间卷积网络。

与 MLP 用同一套 Eq.(10)，区别只在 f 的形状：
    用 nfilt 个长度为 lfilt 的一维卷积核，沿时间轴滑动，捕捉"连续几个时间点
    如何共同决定当前变化"这种局部时序模式。

为什么不做空间卷积：论文明确说"脑区编号是任意的"，把第 3 个脑区和第 4 个
脑区当成空间上相邻是没有意义的，所以卷积只在时间维做。

结构：输入 (n 通道, d 时刻) -> Conv1d -> BN -> ReLU -> AvgPool -> Dropout
-> 展平 -> 全连接 -> n 个输出。
"""

from __future__ import annotations

import math

import numpy as np
import torch.nn as nn

from ._nn_base import LaggedNN


class CNN1D(nn.Module):
    def __init__(self, n_ch: int, d: int, n_out: int, nfilt: int = 16,
                 lfilt: int = 3, npool: int = 2, dropout: float = 0.4) -> None:
        super().__init__()
        self.conv = nn.Conv1d(n_ch, nfilt, kernel_size=lfilt, padding=lfilt // 2)
        self.bn = nn.BatchNorm1d(nfilt)
        self.act = nn.ReLU()
        self.pool = nn.AvgPool1d(kernel_size=npool, ceil_mode=True)
        self.drop = nn.Dropout(dropout)
        pooled = math.ceil(d / npool)
        self.fc = nn.Linear(nfilt * pooled, n_out)

    def forward(self, x):
        h = self.act(self.bn(self.conv(x)))      # (B, nfilt, d)
        h = self.pool(h)                          # (B, nfilt, d/npool)
        h = h.flatten(1)
        return self.fc(self.drop(h))


class DNNCNN(LaggedNN):
    key = "cnn"
    ppt_label = "DNN (CNN)"

    def __init__(self, d: int = 8, nfilt: int = 16, lfilt: int = 3, npool: int = 2,
                 dropout: float = 0.2, epochs: int = 500, lr: float = 5e-3,
                 weight_decay: float = 1e-5, patience: int = 80,
                 seed: int = 0) -> None:
        super().__init__(d=d, epochs=epochs, lr=lr, weight_decay=weight_decay,
                         patience=patience, seed=seed)
        self.nfilt = nfilt
        self.lfilt = lfilt
        self.npool = npool
        self.dropout = dropout

    def prepare(self, X: np.ndarray) -> np.ndarray:
        # X 的行是 [lag0 全部通道 | lag1 全部通道 | ...]，先摊成 (T, d, n) 再转置
        T, nd = X.shape
        n = nd // self.d
        return X.reshape(T, self.d, n).transpose(0, 2, 1)

    def build_net(self, n: int) -> nn.Module:
        return CNN1D(n, self.d, n, self.nfilt, self.lfilt, self.npool, self.dropout)
