"""模型 3/11：Linear with HRF——把"神经状态"和"BOLD 观测"分开的线性模型。

论文 Eq.(7)：
    x(t) - x(t-1) = W x(t-1) + G1(q) e1(t)          <- 神经层的线性动力学
    y(t)           = H(q) x(t) + G2(q) e2(t)        <- HRF 滤波得到 BOLD
    H(q) = sum_p diag(H[:, p]) q^{-p}                <- 每个脑区一条 FIR 的 HRF

为什么需要它
------------
BOLD 不是神经放电，而是血氧变化的滞后反映：神经活动后 1~6 秒 BOLD 才到峰。
直接对 BOLD 建线性模型（模型 1）会把这段延迟算进"连接强度"里，估出的 W 有偏。
这个模型先把 BOLD 反卷积回神经层，在神经层上估 W，再正向卷积回 BOLD。

实现说明（与论文的差异）
------------------------
论文允许 e1、e2 都是有色噪声，用 G1、G2 两个逆 FIR 滤波器描述，并用 EM 迭代。
完整版参数极多、极难收敛（论文原话 "extremely difficult to fit"）。
这里保留 W + 区域特异 HRF 两个核心，把噪声滤波器取为白噪声（G1 = G2 = 1），
用"因果 EMA 估状态 → 估 W → 估 H"的坐标上升代替 EM。
注意一个理论事实：线性滤波与线性动力学可交换，所以在无观测噪声、纯线性的数据上，
本模型会退化成 BOLD 层线性模型（模型 1）——这不是 bug，正是论文的核心论点。
这不影响它作为"神经层线性模型"的定位，但参数数明显少于原文。
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Lasso

from ..base import DynamicsModel
from ..data import causal_smooth, hrf_basis


def combine_hrf_output(X: np.ndarray, Xnext: np.ndarray, H: np.ndarray) -> np.ndarray:
    """把神经状态与 HRF 合成 BOLD 预测。

    yhat(t) = H[:, 0] * x(t) + sum_{p>=1} H[:, p] * x(t-p)
    其中 x(t) 用模型推出来的预测值，x(t-p) 用反卷积得到的历史观测值——
    这正是"一步预测"该有的信息集，不含未来。
    """
    N = X.shape[0]
    nh = H.shape[1]
    C = np.zeros((N - 1, X.shape[1]))
    for p in range(nh):
        if p == 0:
            C += H[:, 0] * Xnext
            continue
        t = np.arange(1, N)
        ok = t - p >= 0
        C[ok] += H[:, p] * X[t[ok] - p]
    return C


def fit_hrf(X: np.ndarray, Y: np.ndarray, nh: int, tr: float = 0.72,
            nonneg: bool = True) -> np.ndarray:
    """给定状态序列，逐区域估 FIR 形式的 HRF。

    nonneg=True 用非负最小二乘（HRF 幅度不该为负，对应"神经活动引起正的血氧响应"）；
    状态本身被平滑过时，H 需要承担"去平滑"的角色，负系数是必要的，此时取 False。

    归一化到和为 1：消除 x 与 H 之间的尺度不可辨识（c*x 配 H/c 给出同样的 y）。
    """
    from scipy.optimize import nnls

    N, n = X.shape
    H = np.zeros((n, nh))
    fallback = hrf_basis(tr, nh)
    for i in range(n):
        design = np.column_stack([
            np.r_[np.zeros(k), X[: N - k, i]] for k in range(nh)
        ])
        if nonneg:
            coef, _ = nnls(design, Y[:, i])
        else:
            coef, *_ = np.linalg.lstsq(design, Y[:, i], rcond=None)
        s = coef.sum()
        H[i] = coef / s if s > 1e-6 else fallback
    return H


class LinearWithHRF(DynamicsModel):
    key = "linear_hrf"
    family = "线性"
    ppt_label = "Linear with HRF"

    def __init__(self, nh: int = 5, alpha: float = 5e-4, n_iter: int = 4,
                 tr: float = 0.72, spans: tuple[int, ...] = (0, 1, 2, 4, 8)) -> None:
        super().__init__()
        self.nh = nh
        self.alpha = alpha
        self.n_iter = n_iter
        self.tr = tr
        self.spans = spans
        self.span_ = 0

    # ------------------------------------------------------------------
    def _states(self, Y: np.ndarray, span: int) -> np.ndarray:
        """得到"神经状态"的估计。

        span=0 表示不平滑，直接令 x = y（此时模型退化为 BOLD 层线性模型）；
        span>0 用因果指数平滑（EMA）压掉观测噪声，代价是引入滞后。

        平滑跨度不是在代码里写死的，而是在训练集上按预测误差选出来的——
        这是模型选择，不是调参作弊。为什么不用严格的 FIR 反卷积：BOLD 的 HRF
        是低通滤波器且第一个抽头接近 0，其逆滤波器增益上千倍，数值上必然崩。
        """
        if span <= 0:
            return Y.copy()
        return causal_smooth(Y, span=span)

    def _fit_hrf(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return fit_hrf(X, Y, self.nh, self.tr, nonneg=True)

    def _fit_W(self, X: np.ndarray) -> np.ndarray:
        dy = X[1:] - X[:-1]
        Xp = X[:-1]
        n = X.shape[1]
        W = np.zeros((n, n))
        for i in range(n):
            model = Lasso(alpha=self.alpha, fit_intercept=False, max_iter=5000)
            model.fit(Xp, dy[:, i])
            W[i] = model.coef_
        return W

    def _train_score(self, Y: np.ndarray) -> float:
        Yhat = self.predict(Y)
        valid = ~np.isnan(Yhat).any(axis=1)
        return float(np.mean((Y[valid] - Yhat[valid]) ** 2))

    # ------------------------------------------------------------------
    def fit(self, Y: np.ndarray) -> "LinearWithHRF":
        n = Y.shape[1]
        best = (np.inf, 0, None, None)
        for span in self.spans:
            H = np.tile(hrf_basis(self.tr, self.nh), (n, 1))
            local = (np.inf, None, None)
            for _ in range(self.n_iter):
                X = self._states(Y, span)
                W = self._fit_W(X)
                H = self._fit_hrf(X, Y)
                self.W_, self.H_, self.span_ = W, H, span
                err = self._train_score(Y)
                if err < local[0]:
                    local = (err, W, H)
            if local[0] < best[0]:
                best = (local[0], span, local[1], local[2])
        _, self.span_, self.W_, self.H_ = best
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        N = Y.shape[0]
        X = self._states(Y, self.span_)
        Xnext = X[:-1] + X[:-1] @ self.W_.T
        Yhat = np.full_like(Y, np.nan)
        Yhat[1:] = combine_hrf_output(X, Xnext, self.H_)
        return Yhat
