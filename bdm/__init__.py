"""bdm: 脑动力学十一种线性/非线性模型的最小实现。

参考: Nozari et al., "Is the brain macroscopically linear? A system identification
of resting state dynamics" (arXiv:2012.12351), Table 1 与 Methods。

统一约定
--------
* 数据 Y 形状为 (N, n)：N 个时间点，n 个脑区（或 iEEG 通道）。
* 所有模型预测的是 "一阶差分" dy(t) = y(t) - y(t-1)，再由 y(t-1) + dy 得到 yhat(t)，
  这与论文 Eq.(4)/(11) 的离散化形式完全一致。
* 论文的三个评价指标：R^2、残差白度 Q、计算耗时，见 metrics.py。
"""

from .base import DynamicsModel
from .metrics import r2_score, whiteness_test

__all__ = ["DynamicsModel", "r2_score", "whiteness_test"]
__version__ = "1.0.0"
