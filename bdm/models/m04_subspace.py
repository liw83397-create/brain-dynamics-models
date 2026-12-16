"""模型 4/11：Subspace——放弃生理可解释性的子空间辨识模型。

论文 Eq.(8)：
    x(t) - x(t-1) = W x(t-1) + e1(t)
    y(t)           = C x(t) + e2(t)

与模型 3 的区别只有一句话：**状态 x 不再是"神经活动"，而是数据里最大的
几个低维规律**。状态维度 m 由我们自己挑（论文 fMRI 取 25、iEEG 取 436 量级），
不由生理决定，所以叫"抽象状态"。

好处：参数少、有闭式解、数值稳定，是控制系统里用了几十年的标准做法（N4SID）。
坏处：x 没有名字，你没法指着某个维度说"这是 DMN"。

实现：标准 N4SID（MOESP 形式）
--------------------------------
1. 把数据排成块 Hankel 矩阵：过去块 Yp、未来块 Yf；
2. 求未来块在"过去块张成的空间"上的正交投影 Π；
3. 对 Π 做 SVD，截断到 m 个奇异值，得到可观测性矩阵 Γ 与状态序列 X；
4. A、C 直接从 Γ 的两段读出（Γ 上移 n 行再最小二乘）；
5. Kalman 增益 K 由观测新息与状态增量回归得到；
6. 预测时对新数据跑一步 Kalman 滤波——用观测不断校正内部状态，
   否则纯靠 A 递推会很快衰减到零。
"""

from __future__ import annotations

import numpy as np

from ..base import DynamicsModel


def _stabilize(A: np.ndarray, radius: float = 0.98) -> np.ndarray:
    """把 A 的谱半径压到 radius 以内。

    子空间辨识直接用有限样本估 A，偶尔会得到一个特征值略大于 1 的估计，
    一步预测时会被指数放大成天文数字（R^2 变成 -1e19）。真实系统是稳定的，
    这里做一步谱修正，属于工程上必要的稳健化处理。
    """
    vals, vecs = np.linalg.eig(A)
    r = np.abs(vals).max()
    if r <= radius:
        return A
    vals = vals * (radius / r)
    A2 = np.real(vecs @ np.diag(vals) @ np.linalg.inv(vecs))
    return A2


def _block_hankel(Y: np.ndarray, start: int, rows: int, cols: int) -> np.ndarray:
    """块 Hankel 矩阵：第 k 个块行是 Y[start+k : start+k+cols] 的转置。

    结果是 (rows*n, cols)：每个块行占 n 行，块内沿时间滑动。
    """
    return np.vstack([Y[start + k: start + k + cols].T for k in range(rows)])


class SubspaceModel(DynamicsModel):
    key = "subspace"
    family = "线性"
    ppt_label = "Subspace"

    def __init__(self, order: int = 6, block_rows: int = 8,
                 ridge: float = 1e-8, tune: bool = True) -> None:
        super().__init__()
        self.order = order
        self.block_rows = block_rows
        self.ridge = ridge
        self.tune = tune

    # ------------------------------------------------------------------
    def fit(self, Y: np.ndarray) -> "SubspaceModel":
        # 状态维度是唯一的结构超参，在训练集内部再切一段做验证来选，
        # 避免"用测试集挑超参"这种自欺欺人的做法。
        if self.tune:
            k = int(len(Y) * 0.8)
            best = (np.inf, self.order, self.block_rows)
            for order, rows in ((4, 8), (6, 8), (8, 8), (10, 10)):
                try:
                    probe = SubspaceModel(order=order, block_rows=rows, tune=False)
                    probe.fit(Y[:k])
                    err = np.mean((Y[k:] - probe.predict(Y[k:]))[1:] ** 2)
                    if err < best[0]:
                        best = (err, order, rows)
                except Exception:
                    continue
            self.order, self.block_rows = best[1], best[2]
        self._fit_full(Y)
        return self

    def _fit_full(self, Y: np.ndarray) -> "SubspaceModel":
        N, n = Y.shape
        i = self.block_rows
        j = N - 2 * i + 1
        if j < self.order * 2:
            raise ValueError("样本太少，无法辨识子空间模型")

        Yp = _block_hankel(Y, 0, i, j)      # (i*n, j) 过去
        Yf = _block_hankel(Y, i, i, j)      # (i*n, j) 未来

        # 正交投影 Π = Yf P_{Yp}（Yp 行空间上的投影）
        YpYpT = Yp @ Yp.T + self.ridge * np.eye(Yp.shape[0])
        Pi = Yf @ Yp.T @ np.linalg.solve(YpYpT, Yp)

        U, S, _ = np.linalg.svd(Pi, full_matrices=False)
        m = int(min(self.order, S.size))
        keep = S[:m] > 1e-10 * S[0]
        m = int(keep.sum())
        if m < 1:
            raise ValueError("投影矩阵秩为零，无法辨识")

        Gamma = U[:, :m] * np.sqrt(S[:m])            # 可观测性矩阵 (i*n, m)
        self.C_ = Gamma[:n]                           # 观测矩阵
        if i > 1:
            G1 = Gamma[: n * (i - 1)]
            G2 = Gamma[n:]
            M, *_ = np.linalg.lstsq(G1, G2, rcond=None)
            # Γ1 A = Γ2，最小二乘解 M 就是 A 本身，不能转置
            self.A_ = M
        else:
            self.A_ = np.eye(m)
        X = (U[:, :m].T @ Pi) / np.sqrt(S[:m])[:, None]   # 状态序列 (m, j)

        # Kalman 增益：观测新息 -> 状态增量
        y_hat = (self.C_ @ X).T                       # (j, n)
        innov = Yf[:n].T - y_hat
        dX = X[:, 1:] - self.A_ @ X[:, :-1]
        Kt, *_ = np.linalg.lstsq(innov[:-1], dX.T, rcond=None)
        self.K_ = Kt.T                                # (m, n)

        self.A_ = _stabilize(self.A_)
        self.state_dim_ = m
        self.gain_ = self._calibrate(Y)
        self.fitted_ = True
        return self

    def _raw_pred(self, Y: np.ndarray) -> np.ndarray:
        """Kalman 滤波给出的 y(t) 先验预测（未校准）。"""
        N = Y.shape[0]
        x = np.zeros(self.state_dim_)
        P = np.full_like(Y, np.nan)
        for t in range(N):
            P[t] = self.C_ @ x                 # 用 t-1 及以前的信息预测 t
            e = Y[t] - P[t]
            x = self.A_ @ (x + self.K_ @ e)
        P[0] = np.nan
        return P

    def _calibrate(self, Y: np.ndarray) -> np.ndarray:
        """逐通道校准增益。

        Kalman 一步预测天然偏保守（增益不是最优时预测会向均值收缩），
        表现为 dy 被系统性压小、R^2 反而低于零模型。这里在训练集上回归一个
        标量增益把幅度校回来，属于标准的预测校准，不引入任何测试信息。
        """
        self.gain_ = np.ones(Y.shape[1])
        P = self._raw_pred(Y)
        dy_pred = P[1:] - Y[:-1]
        dy_true = np.diff(Y, axis=0)
        g = np.sum(dy_true * dy_pred, 0) / np.maximum(np.sum(dy_pred ** 2, 0), 1e-12)
        return np.clip(g, 0.0, 3.0)

    def predict(self, Y: np.ndarray) -> np.ndarray:
        P = self._raw_pred(Y)
        gain = getattr(self, "gain_", np.ones(Y.shape[1]))
        Yhat = np.full_like(Y, np.nan)
        Yhat[1:] = Y[:-1] + gain * (P[1:] - Y[:-1])
        return Yhat
