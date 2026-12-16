"""论文使用的三个评价指标。

1. R^2 —— 归一化预测误差，分母是"常数预测器" yhat = ybar，对应论文 Results 的
   predictive power（Fig.2a/3a）。论文特别强调：它的分母不是方差，而是相对
   常数预测的改进量。
2. 残差白度 Q —— Box-Pierce 多变量 portmanteau 统计量，用打乱时间索引 100 次
   生成零分布取 95% 分位作阈值（论文 Methods "Multivariate test of whiteness"）。
   残差越"白"，说明时序动态被模型吃干净了。
3. 耗时 —— 论文把 CPU 时间作为复杂度指标（Fig.2e/3e）。
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np


def r2_score(Y: np.ndarray, Yhat: np.ndarray) -> np.ndarray:
    """逐通道 R^2，只在两数组都非 NaN 的位置计算。

    返回形状 (n,) 的数组。R^2 <= 0 表示还不如直接用通道均值预测。
    """
    valid = ~(np.isnan(Y) | np.isnan(Yhat))
    out = np.full(Y.shape[1], np.nan)
    for i in range(Y.shape[1]):
        m = valid[:, i]
        if m.sum() < 3:
            continue
        y, yh = Y[m, i], Yhat[m, i]
        sse = np.sum((y - yh) ** 2)
        sst = np.sum((y - y.mean()) ** 2)
        out[i] = 1.0 - sse / sst if sst > 0 else np.nan
    return out


def _cross_corr(resid: np.ndarray, lag: int) -> np.ndarray:
    N = resid.shape[0]
    if lag == 0:
        return resid.T @ resid / N
    return resid[lag:].T @ resid[:-lag] / N


def whiteness_test(
    resid: np.ndarray,
    max_lag: int = 10,
    n_shuffle: int = 100,
    seed: int = 0,
) -> dict:
    """Box-Pierce 多变量白度检验。

    Q = (N-M) * sum_i trace( R(i)' R(0)^-1 R(i) R(0)^-1 )
    R(0) 用伪逆，因为实际数据下它常常接近奇异（论文原话）。
    零分布通过随机打乱时间索引得到，不用渐近 chi^2（论文发现 Q 并不服从 chi^2）。
    """
    resid = np.asarray(resid, dtype=float)
    N = resid.shape[0]
    if N <= max_lag + 5:
        return {"Q": np.nan, "Q_thr": np.nan, "p_value": np.nan, "frac_below": np.nan}

    R0 = _cross_corr(resid, 0)
    R0_inv = np.linalg.pinv(R0)

    def stat(r: np.ndarray) -> float:
        total = 0.0
        for i in range(1, max_lag + 1):
            Ri = _cross_corr(r, i)
            total += np.trace(Ri.T @ R0_inv @ Ri @ R0_inv)
        return (N - max_lag) * total

    Q = stat(resid)
    rng = np.random.default_rng(seed)
    null = np.array([stat(resid[rng.permutation(N)]) for _ in range(n_shuffle)])
    Q_thr = float(np.percentile(null, 95))
    return {
        "Q": float(Q),
        "Q_thr": Q_thr,
        "p_value": float((null >= Q).mean()),
        "frac_below": float((null < Q).mean()),
    }


@contextmanager
def timer():
    """记录一段代码的墙钟时间（秒）。"""
    box = {"seconds": np.nan}
    t0 = time.perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - t0
