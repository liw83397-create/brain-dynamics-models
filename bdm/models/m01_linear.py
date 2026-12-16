"""模型 1/11：Linear (dense) / Linear (sparse)——BOLD/LFP 层面的线性模型。

论文 Eq.(5)：
    y(t) - y(t-1) = W y(t-1) + e(t)

要点
----
* 令 y = x（Eq.11）：直接抛弃"神经状态"这一层，把观测信号本身当成状态。
  这是全部模型里最省事的一个，也是论文最终推荐的一类。
* W 是 n x n 的"有效连接矩阵"，W[i, j] 表示第 j 个脑区当前信号对第 i 个脑区
  下一步变化量的贡献（正促进、负抑制）。
* dense：W 全用最小二乘估（无结构假设，参数 n^2 个，易过拟合）。
* sparse：W 用 L1（LASSO）正则，把大部分元素压到 0，对应"脑网络是稀疏的"
  生理事实。论文对 fMRI 取 lambda=0.95、iEEG 取 1.2（他们的目标函数已归一化，
  与 sklearn 的 alpha 不是同一个刻度，见 NOTES）。
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Lasso

from ..base import DynamicsModel


class LinearDense(DynamicsModel):
    key = "linear_dense"
    family = "线性"
    ppt_label = "Linear (dense)"
    n_lags = 1

    def fit(self, Y: np.ndarray) -> "LinearDense":
        dy = Y[1:] - Y[:-1]
        X = Y[:-1]
        # 无截距，与论文 Eq.(5) 一致
        self.W_, *_ = np.linalg.lstsq(X, dy, rcond=None)  # (n, n)
        self.W_ = self.W_.T
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        Yhat = np.full_like(Y, np.nan)
        Yhat[1:] = Y[:-1] + Y[:-1] @ self.W_.T
        return Yhat


class LinearSparse(LinearDense):
    key = "linear_sparse"
    ppt_label = "Linear (sparse)"

    def __init__(self, alpha: float = 5e-4, max_iter: int = 5000) -> None:
        super().__init__()
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, Y: np.ndarray) -> "LinearSparse":
        dy = Y[1:] - Y[:-1]
        X = Y[:-1]
        n = Y.shape[1]
        W = np.zeros((n, n))
        for i in range(n):
            model = Lasso(alpha=self.alpha, fit_intercept=False, max_iter=self.max_iter)
            model.fit(X, dy[:, i])
            W[i] = model.coef_
        self.W_ = W
        self.fitted_ = True
        return self

    def sparsity(self) -> float:
        """非零元素占比，用来直观检查正则强度是否合适。"""
        return float((np.abs(self.W_) > 1e-8).mean())
