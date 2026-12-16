"""深度模型（MLP / CNN / LSTM）共用的滞后输入脚手架。

三个网络的输入都是"过去 d 个时间点"，输出都是"下一步的变化量 dy"，
只是在中间怎么算不同。把这层重复逻辑抽出来，模型文件里只剩下网络结构本身。
"""

from __future__ import annotations

import numpy as np

from ..base import DynamicsModel
from ..nn_utils import batched_predict, train_regressor


class LaggedNN(DynamicsModel):
    family = "深度学习"

    def __init__(self, d: int = 1, epochs: int = 600, lr: float = 1e-2,
                 weight_decay: float = 1e-5, patience: int = 80,
                 seed: int = 0) -> None:
        super().__init__()
        self.d = d
        self.n_lags = d
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.seed = seed
        self.net_ = None

    def build_net(self, n: int):
        raise NotImplementedError

    def prepare(self, X: np.ndarray) -> np.ndarray:
        """把 (T, n*d) 的滞后矩阵整理成网络需要的形状。默认不变。"""
        return X

    def fit(self, Y: np.ndarray) -> "LaggedNN":
        d = self.d
        X = self.lagged(Y, d)
        dy = Y[d:] - Y[d - 1: Y.shape[0] - 1]
        self.n_features_ = Y.shape[1]
        self.net_ = self.build_net(Y.shape[1])
        train_regressor(
            self.net_, self.prepare(X), dy,
            epochs=self.epochs, lr=self.lr, weight_decay=self.weight_decay,
            patience=self.patience, seed=self.seed,
        )
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        d = self.d
        X = self.lagged(Y, d)
        dy_hat = batched_predict(self.net_, self.prepare(X))
        Yhat = np.full_like(Y, np.nan)
        Yhat[d:] = Y[d - 1: Y.shape[0] - 1] + dy_hat
        return Yhat
