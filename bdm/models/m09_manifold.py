"""模型 9/11：Manifold——流形上的局部线性回归。

核心思想一句话：**全局非线性 = 很多个局部线性拼起来**。

把脑状态看成高维空间里一张弯曲的曲面（流形），在任意一个点附近，曲面足够光滑，
就可以用一个线性平面去逼近。预测时：
    1. 找到与当前状态"距离近"的一批训练样本（高斯窗加权）；
    2. 只用这批样本拟合一个线性模型 f(z) ~= c + W(z - z0)；
    3. 在这个点上取值 c 作为预测。

公式（论文 Methods）：窗口宽度 h 是唯一的结构超参，h 越大越接近全局线性，
h 越小越能贴合局部曲率但越容易过拟合噪声。

一个值得记住的结论：论文在真实 fMRI 上把 h 调到 830（非常大），此时这个模型
实际上退化成了全局线性模型——这是论文"宏观脑动力学看起来是线性的"的重要证据。
"""

from __future__ import annotations

import numpy as np

from ..base import DynamicsModel


class Manifold(DynamicsModel):
    key = "manifold"
    family = "非线性"
    ppt_label = "Manifold"

    def __init__(self, d: int = 1, h_rel: float = 1.0, n_neighbors: int = 200,
                 ridge: float = 1e-4) -> None:
        super().__init__()
        self.d = d
        self.n_lags = d
        self.h_rel = h_rel
        self.n_neighbors = n_neighbors
        self.ridge = ridge

    def fit(self, Y: np.ndarray) -> "Manifold":
        d = self.d
        self.X_ = self.lagged(Y, d)
        self.dY_ = Y[d:] - Y[d - 1: Y.shape[0] - 1]
        # 窗口宽度按训练样本间距离的中位数缩放，避免依赖数据量纲
        mu = self.X_.mean(0)
        scale = np.median(np.linalg.norm(self.X_ - mu, axis=1))
        self.h_ = float(self.h_rel * max(scale, 1e-6))
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        d = self.d
        Q = self.lagged(Y, d)
        M = len(self.X_)
        k = min(self.n_neighbors, M)
        dim = self.X_.shape[1]
        out = np.zeros((len(Q), self.dY_.shape[1]))

        for t, q in enumerate(Q):
            dist = np.linalg.norm(self.X_ - q, axis=1)
            idx = np.argpartition(dist, k - 1)[:k] if k < M else np.arange(M)
            dk = dist[idx]
            w = np.exp(-0.5 * (dk / self.h_) ** 2)
            if w.sum() < 1e-12:
                out[t] = self.dY_[idx].mean(0)
                continue
            # 设计矩阵：[1, x - q]，对局部线性项中心化可提高条件数
            A = np.column_stack([np.ones(k), self.X_[idx] - q])
            Aw = A * w[:, None]
            G = A.T @ Aw + self.ridge * np.eye(dim + 1)
            rhs = Aw.T @ self.dY_[idx]
            beta = np.linalg.solve(G, rhs)
            out[t] = beta[0]          # 在 z = q 处取值，斜率项自动消失

        Yhat = np.full_like(Y, np.nan)
        Yhat[d:] = Y[d - 1: Y.shape[0] - 1] + out
        return Yhat
