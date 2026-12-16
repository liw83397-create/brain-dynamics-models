"""所有模型的公共接口。

设计原则：每个模型只做两件事——拟合 W/参数，和给出一步预测。
这样十一个模型可以被 run_all.py 用同一套循环驱动，指标也完全可比。
"""

from __future__ import annotations

import numpy as np


class DynamicsModel:
    """一步预测模型基类。

    子类必须实现 ``fit`` 和 ``predict``。``predict`` 返回与输入同形状的数组，
    无法预测的时刻（前 d 个时间点）填 NaN，方便统一计算指标。
    """

    key: str = "base"
    family: str = "base"
    ppt_label: str = ""
    n_lags: int = 1

    def __init__(self) -> None:
        self.fitted_ = False

    def fit(self, Y: np.ndarray) -> "DynamicsModel":
        raise NotImplementedError

    def predict(self, Y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_predict(self, Y_train: np.ndarray, Y_test: np.ndarray) -> np.ndarray:
        self.fit(Y_train)
        return self.predict(Y_test)

    def residuals(self, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (残差矩阵, 有效行掩码)。残差定义 e(t) = y(t) - yhat(t|t-1)。"""
        Yhat = self.predict(Y)
        valid = ~np.isnan(Yhat).any(axis=1)
        return (Y - Yhat)[valid], valid

    @staticmethod
    def lagged(Y: np.ndarray, d: int) -> np.ndarray:
        """构造滞后设计矩阵。

        返回形状 (N-d, d*n)，第 t 行为 [y(t), y(t-1), ..., y(t-d+1)]，
        与 dy(t+1) 对齐，即用前 d 个时间点预测下一个时间点的变化量。
        """
        N, n = Y.shape
        blocks = [Y[d - k - 1: N - k - 1] for k in range(d)]
        return np.hstack(blocks)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.key})"
