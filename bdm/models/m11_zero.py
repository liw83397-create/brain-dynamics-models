"""模型 11/11：Zero——零模型（基线）。

论文 Eq.(12)：
    y(t) - y(t-1) = e(t)    <=>    yhat(t|t-1) = y(t-1)

它就是"下一时刻和这一时刻一样"（随机游走 / 零阶保持）。看起来什么都没做，
但它是十一个模型里最关键的一个：

* R^2 的分母正是"用通道均值预测"的误差。如果某个模型 R^2 只比零模型高一点点，
  那点"预测能力"很可能只是信号的自相关，而不是真的学到了动力学；
* 论文特别指出，零模型常常比常数预测器（yhat = ybar）更好，所以不能拿
  "R^2 > 0" 当作模型有效的证据，必须和零模型比。
"""

from __future__ import annotations

import numpy as np

from ..base import DynamicsModel


class ZeroModel(DynamicsModel):
    key = "zero"
    family = "基线"
    ppt_label = "Zero"

    def fit(self, Y: np.ndarray) -> "ZeroModel":
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        Yhat = np.full_like(Y, np.nan)
        Yhat[1:] = Y[:-1]
        return Yhat
