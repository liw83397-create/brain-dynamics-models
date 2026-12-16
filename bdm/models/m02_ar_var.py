"""模型 2/11：AR / VAR 系列——带高阶滞后的线性模型。

论文 Eq.(6)：
    y(t) - y(t-1) = W y(t-1) + D2 y(t-2) + ... + Dd y(t-d) + e(t)

与模型 1 的唯一区别是多了 d-1 个历史滞后项。为什么要加：
* fMRI 采样率低（TR=720ms），记忆短，d=2~3 足够（1.44~2.16s）；
* iEEG 采样率高（500Hz），0.2s 内就有 100 个点，d 要取到 100 才抓得住。

三种形态（论文 Table 1）：
* AR-d (sparse)：W 稀疏、D2..Dd 强制为对角（每个脑区只和自己的历史耦合）；
* VAR-d (sparse)：D2..Dd 也是完整矩阵（脑区之间的滞后耦合全部放开）；
* AR-d (scalar)：每个脑区完全独立，各跑一个单变量 AR——n 个互不相干的模型。

注意：d 越大参数越多（n^2 * d），过拟合风险和耗时都线性上升，
论文里 AR-100 的耗时是 AR-2 的 20~30 倍。
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Lasso

from ..base import DynamicsModel


def _regress(X: np.ndarray, y: np.ndarray, alpha: float, max_iter: int = 5000) -> np.ndarray:
    """alpha>0 走 LASSO，alpha==0 走普通最小二乘。"""
    if alpha > 0:
        model = Lasso(alpha=alpha, fit_intercept=False, max_iter=max_iter)
        model.fit(X, y)
        return model.coef_.copy()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


class SparseAR(DynamicsModel):
    """W 稀疏 + 滞后矩阵可为对角（AR）或完整（VAR）。"""

    key = "ar_var"
    family = "线性"
    ppt_label = "AR / VAR 系列"

    def __init__(self, d: int = 2, alpha: float = 5e-4,
                 diagonal_lags: bool = True, max_iter: int = 5000) -> None:
        super().__init__()
        self.d = d
        self.n_lags = d
        self.alpha = alpha
        self.diagonal_lags = diagonal_lags
        self.max_iter = max_iter

    def _design(self, Y: np.ndarray, i: int) -> np.ndarray:
        """第 i 个通道的设计矩阵：lag1 取全部通道，后续滞后按配置取对角或全通道。"""
        N, _ = Y.shape
        d = self.d
        cols = [Y[d - 1: N - 1]]
        for k in range(2, d + 1):
            lag = Y[d - k: N - k]
            cols.append(lag[:, [i]] if self.diagonal_lags else lag)
        return np.hstack(cols)

    def fit(self, Y: np.ndarray) -> "SparseAR":
        N, n = Y.shape
        d = self.d
        dy = Y[d:] - Y[d - 1: N - 1]
        self.W_ = np.zeros((n, n))
        shape = (n,) if self.diagonal_lags else (n, n)
        self.D_ = [np.zeros(shape) for _ in range(d - 1)]

        for i in range(n):
            coef = _regress(self._design(Y, i), dy[:, i], self.alpha, self.max_iter)
            self.W_[i] = coef[:n]
            off = n
            for k in range(d - 1):
                width = 1 if self.diagonal_lags else n
                seg = coef[off: off + width]
                self.D_[k][i] = seg[0] if self.diagonal_lags else seg
                off += width
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        N, n = Y.shape
        d = self.d
        dy = np.zeros((N, n))
        for t in range(d, N):
            acc = Y[t - 1] @ self.W_.T
            for k in range(d - 1):
                lag = Y[t - 2 - k]
                acc = acc + (lag * self.D_[k] if self.diagonal_lags else lag @ self.D_[k].T)
            dy[t] = acc
        Yhat = np.full_like(Y, np.nan)
        Yhat[d:] = Y[d - 1: N - 1] + dy[d:]
        return Yhat


class ScalarAR(DynamicsModel):
    """每个脑区独立建模（AR-d scalar）：n 个互不相干的单变量 AR。"""

    key = "ar_scalar"
    family = "线性"
    ppt_label = "AR (scalar)"

    def __init__(self, d: int = 5, alpha: float = 0.0, max_iter: int = 5000) -> None:
        super().__init__()
        self.d = d
        self.n_lags = d
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, Y: np.ndarray) -> "ScalarAR":
        N, n = Y.shape
        d = self.d
        dy = Y[d:] - Y[d - 1: N - 1]
        self.coef_ = np.zeros((n, d))
        for i in range(n):
            X = np.column_stack([Y[d - k: N - k, i] for k in range(1, d + 1)])
            self.coef_[i] = _regress(X, dy[:, i], self.alpha, self.max_iter)
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        N, n = Y.shape
        d = self.d
        Yhat = np.full_like(Y, np.nan)
        for t in range(d, N):
            acc = np.zeros(n)
            for k in range(1, d + 1):
                acc += self.coef_[:, k - 1] * Y[t - k]
            Yhat[t] = Y[t - 1] + acc
        return Yhat
