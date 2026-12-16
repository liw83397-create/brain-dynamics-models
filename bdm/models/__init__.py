"""十一个模型族的注册表。

顺序严格按 PPT《有关脑动力学的十一种线性和非线性模型》的讲述顺序，
方便代码、PPT、说明文档三边对照。每个族内可以有一到两个具体实现
（例如 Linear 有 dense/sparse，MMSE 有 pairwise/scalar），
它们共享同一个族编号和同一段讲解。

深度模型与 NMM 依赖 PyTorch，这里用惰性导入：没装 torch 时，
其余七个模型照常可用，只有第 5、6、7、8 族会明确报"缺 torch"。
"""

from __future__ import annotations

import importlib

from .m01_linear import LinearDense, LinearSparse
from .m02_ar_var import SparseAR, ScalarAR
from .m03_linear_hrf import LinearWithHRF
from .m04_subspace import SubspaceModel
from .m09_manifold import Manifold
from .m10_mmse import MMSEScalar, MMSEPairwise
from .m11_zero import ZeroModel

# 需要 torch 的模型：只在真正用到时才导入
_TORCH_MODELS = {
    "MINDy": ("m05_nmm", "MINDy", {}),
    "MINDyWithHRF": ("m05_nmm", "MINDyWithHRF", {}),
    "DNNMLP": ("m06_mlp", "DNNMLP", {}),
    "DNNCNN": ("m07_cnn", "DNNCNN", {}),
    "DNNLSTM": ("m08_lstm", "DNNLSTM", {}),
}


def _load(name: str, **kw):
    module, cls, base = _TORCH_MODELS[name]
    mod = importlib.import_module(f".{module}", package=__name__)
    return getattr(mod, cls)(**{**base, **kw})


def __getattr__(name: str):
    if name in _TORCH_MODELS:
        module, cls, base = _TORCH_MODELS[name]
        mod = importlib.import_module(f".{module}", package=__name__)
        obj = getattr(mod, cls)

        def factory(**kw):
            return obj(**{**base, **kw})

        return factory if name in ("DNNLSTM",) else obj
    raise AttributeError(name)


FAMILIES: list[dict] = [
    {
        "no": 1,
        "name": "Linear (dense) / Linear (sparse)",
        "nature": "线性",
        "idea": "直接把观测信号当状态，脑区之间线性耦合；dense 全连接，sparse 用 L1 压成稀疏。",
        "factory": [("Linear (dense)", lambda: LinearDense()),
                    ("Linear (sparse)", lambda: LinearSparse())],
    },
    {
        "no": 2,
        "name": "AR / VAR 系列",
        "nature": "线性",
        "idea": "在 Linear 上加入 d 阶历史滞后；AR 的滞后矩阵为对角，VAR 放开为完整矩阵。",
        "factory": [("AR-2 (sparse)", lambda: SparseAR(d=2, alpha=5e-4, diagonal_lags=True)),
                    ("VAR-2 (sparse)", lambda: SparseAR(d=2, alpha=5e-4, diagonal_lags=False)),
                    ("AR-8 (scalar)", lambda: ScalarAR(d=8))],
    },
    {
        "no": 3,
        "name": "Linear with HRF",
        "nature": "线性",
        "idea": "把神经状态与 BOLD 分开：神经层线性动力学，再用区域特异的 HRF 卷成 BOLD。",
        "factory": [("Linear w/ HRF", lambda: LinearWithHRF())],
    },
    {
        "no": 4,
        "name": "Subspace",
        "nature": "线性",
        "idea": "放弃生理含义，用子空间辨识找数据自身的低维状态，配稳态 Kalman 预测。",
        "factory": [("Subspace", lambda: SubspaceModel())],
    },
    {
        "no": 5,
        "name": "NMM / NMM with HRF",
        "nature": "非线性",
        "idea": "神经质量模型：sigmoid 饱和的非线性耦合，NMM w/ HRF 再把 BOLD 延迟卷进来。",
        "factory": [("NMM (MINDy)", lambda: _load("MINDy")),
                    ("NMM w/ HRF", lambda: _load("MINDyWithHRF"))],
    },
    {
        "no": 6,
        "name": "DNN (MLP)",
        "nature": "深度学习",
        "idea": "纯黑箱：过去 d 个时间点摊平，几层全连接直接回归下一步变化量。",
        "factory": [("DNN (MLP)", lambda: _load("DNNMLP"))],
    },
    {
        "no": 7,
        "name": "DNN (CNN)",
        "nature": "深度学习",
        "idea": "沿时间轴做一维卷积，抓短窗口内的局部时序模式。",
        "factory": [("DNN (CNN)", lambda: _load("DNNCNN"))],
    },
    {
        "no": 8,
        "name": "LSTM (IIR) / LSTM (FIR)",
        "nature": "深度学习",
        "idea": "门控循环网络；IIR 用全部历史且状态不重置，FIR 只看固定 d 个滞后。",
        "factory": [("LSTM (IIR)", lambda: _load("DNNLSTM", mode="iir")),
                    ("LSTM (FIR)", lambda: _load("DNNLSTM", mode="fir", hidden=8))],
    },
    {
        "no": 9,
        "name": "Manifold",
        "nature": "非线性",
        "idea": "局部线性近似全局非线性：在高维流形上找近邻，用高斯窗加权做局部回归。",
        "factory": [("Manifold", lambda: Manifold())],
    },
    {
        "no": 10,
        "name": "MMSE (pairwise) / MMSE (scalar)",
        "nature": "非线性",
        "idea": "理论最优：条件期望即最小均方误差预测，是所有非线性模型的性能上界。",
        "factory": [("MMSE (scalar)", lambda: MMSEScalar()),
                    ("MMSE (pairwise)", lambda: MMSEPairwise())],
    },
    {
        "no": 11,
        "name": "Zero",
        "nature": "基线",
        "idea": "yhat(t)=y(t-1) 的随机游走基线，用来判断别的模型到底有没有真本事。",
        "factory": [("Zero", lambda: ZeroModel())],
    },
]

__all__ = ["FAMILIES", "LinearDense", "LinearSparse", "SparseAR", "ScalarAR",
           "LinearWithHRF", "SubspaceModel", "Manifold", "MMSEScalar",
           "MMSEPairwise", "ZeroModel"]
