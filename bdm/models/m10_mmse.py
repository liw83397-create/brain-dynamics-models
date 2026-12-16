"""模型 10/11：MMSE (pairwise) / MMSE (scalar)——理论最优的非线性预测器。

这不是"又一个模型"，而是**所有非线性模型的性能上界**。

数学依据：对任意两个随机变量 U、V，给定 V=v 时对 U 的最小均方误差预测就是
条件期望 E[U|V=v]。所以对 y(t)-y(t-1) 的最优非线性预测是：
    标量版：E[ dy_i(t) | y_i(t-1), ..., y_i(t-d) ]      —— 只用自己的历史
    成对版：E[ dy_i(t) | y_j(t-1) ]                     —— 只用另一个脑区的当前值

难在哪：高维条件分布估不出来（n~100 维、样本有限）。所以论文只在两种可行的
降维情形下算了它——这正是上面两个版本存在的原因。

实现：Nadaraya-Watson 核回归。用高斯核（标准差 = beta × 该维度的取值范围）
给训练样本加权，取加权平均作为条件期望。这是论文"N 点加权直方图"的连续版本。

成对版的用法：它为每一对 (i, j) 都给出一个预测，本身不是"一个"模型。
这里在训练集上为每个通道挑出最能预测它的源通道 j，再用同一个 j 做测试集预测，
这样它才能和其他模型放在同一张表里比较。
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors

from ..base import DynamicsModel


class MMSEScalar(DynamicsModel):
    key = "mmse_scalar"
    family = "非线性"
    ppt_label = "MMSE (scalar)"

    def __init__(self, d: int = 3, beta: float = 0.15, n_neighbors: int = 300) -> None:
        super().__init__()
        self.d = d
        self.n_lags = d
        self.beta = beta
        self.n_neighbors = n_neighbors

    def fit(self, Y: np.ndarray) -> "MMSEScalar":
        d = self.d
        self.X_ = self.lagged(Y, d)
        self.dY_ = Y[d:] - Y[d - 1: Y.shape[0] - 1]
        self.sigma_ = np.maximum(self.X_.std(0) * self.beta, 1e-6)
        k = min(self.n_neighbors, len(self.X_))
        self.nn_ = NearestNeighbors(n_neighbors=k).fit(self.X_ / self.sigma_)
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        d = self.d
        Q = self.lagged(Y, d)
        dist, idx = self.nn_.kneighbors(Q / self.sigma_)
        # 自适应带宽：用第 k 个邻居的距离归一化。
        # 高维（n*d 维）下固定 sigma 会让所有权重同时下溢到 0，预测退化成均值；
        # 按最近邻尺度归一化等价于论文"N 点加权直方图"的做法（只用近邻的样本）。
        bw = np.maximum(dist[:, -1:], 1e-12)
        w = np.exp(-0.5 * (dist / bw) ** 2)
        w_sum = w.sum(1, keepdims=True)
        w_sum[w_sum < 1e-12] = 1.0
        out = np.einsum("tk,tkn->tn", w / w_sum, self.dY_[idx])
        Yhat = np.full_like(Y, np.nan)
        Yhat[d:] = Y[d - 1: Y.shape[0] - 1] + out
        return Yhat


class MMSEPairwise(DynamicsModel):
    key = "mmse_pairwise"
    family = "非线性"
    ppt_label = "MMSE (pairwise)"

    def __init__(self, beta: float = 0.15, n_neighbors: int = 300) -> None:
        super().__init__()
        self.beta = beta
        self.n_neighbors = n_neighbors

    # ------------------------------------------------------------------
    def _pair_dy(self, Q: np.ndarray) -> np.ndarray:
        """Q 形状 (T, n)。返回 (T, n, n)：第 j 层是用 y_j(t-1) 预测全部通道的 dy。"""
        T, n = Q.shape
        out = np.zeros((T, n, n))
        for j in range(n):
            q = (Q[:, j] / self.sigma_[j])[:, None]
            dist, idx = self.nn_j_[j].kneighbors(q)
            w = np.exp(-0.5 * dist ** 2)
            ws = w.sum(1, keepdims=True)
            ws[ws < 1e-12] = 1.0
            out[:, :, j] = np.einsum("tk,tkn->tn", w / ws, self.dY_[idx])
        return out

    def fit(self, Y: np.ndarray) -> "MMSEPairwise":
        n = Y.shape[1]
        self.dY_ = Y[1:] - Y[:-1]
        self.x_train_ = Y[:-1]
        self.sigma_ = np.maximum(Y.std(0) * self.beta, 1e-6)
        k = min(self.n_neighbors, len(self.x_train_))
        self.nn_j_ = [
            NearestNeighbors(n_neighbors=k).fit(
                (self.x_train_[:, j] / self.sigma_[j])[:, None]
            )
            for j in range(n)
        ]

        # 训练集上逐对评估 R^2，为每个被预测通道挑一个最优源通道
        dy_hat = self._pair_dy(self.x_train_)                       # (T, n, n)
        sse = ((self.dY_[:, None, :] - dy_hat) ** 2).sum(0)          # (n, n)
        sst = ((self.dY_ - self.dY_.mean(0)) ** 2).sum(0)[None, :]
        r2 = 1.0 - sse / np.maximum(sst, 1e-12)
        self.r2_train_pairs_ = r2
        self.best_source_ = np.nanargmax(r2, axis=0)                 # (n,)
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        n = Y.shape[1]
        dy_all = self._pair_dy(Y[:-1])                               # (T, n, n)
        dy = dy_all[np.arange(len(dy_all))[:, None], np.arange(n)[None, :],
                    self.best_source_[None, :]]
        Yhat = np.full_like(Y, np.nan)
        Yhat[1:] = Y[:-1] + dy
        return Yhat
