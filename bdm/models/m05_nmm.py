"""模型 5/11：NMM / NMM with HRF——神经质量模型（MINDy）。

论文 Eq.(9) / Table 1：
    y(t) - y(t-1) = (W psi_alpha(y(t-1)) - D y(t-1)) * dT + e(t)
    psi_alpha(z) = 1 / (1 + exp(-alpha z)) - 1/2

这是十一个模型里唯一"有生理机制"的非线性模型：
* W 仍是脑区间的有效连接，但作用在 sigmoid 变换后的信号上；
* D 是对角阻尼，代表每个脑区自身的衰减；
* psi 的饱和特性对应神经群体的发放率上限——输入再大，输出也不会线性增长。

名字 NMM = neural mass model，即"一群神经元当成一个整体"的模型。
加 HRF 的版本（NMM w/ HRF）先把 BOLD 反卷积到神经层，拟合 MINDy，再卷回 BOLD，
与模型 3 处理观测延迟的方式完全一样。

拟合方式：用 autograd 求梯度，Adam 优化，损失 = MSE + L1/L2 正则（对应论文
MINDy 的 lam1~lam4）。W 的对角线置零，避免脑区自己预测自己。
"""

from __future__ import annotations

import numpy as np
import torch

from ..base import DynamicsModel
from ..data import causal_smooth, hrf_basis
from .m03_linear_hrf import combine_hrf_output, fit_hrf


def _softplus(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.softplus(x)


class MINDy(DynamicsModel):
    key = "nmm"
    family = "非线性"
    ppt_label = "NMM / NMM with HRF"

    def __init__(
        self,
        alpha0: float = 1.0,
        dt: float = 1.0,
        lam: tuple[float, float, float, float] = (0.01, 0.01, 0.1, 0.5),
        steps: int = 600,
        lr: float = 0.05,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.alpha0 = alpha0
        self.dt = dt
        self.lam = lam
        self.steps = steps
        self.lr = lr
        self.seed = seed

    # ------------------------------------------------------------------
    def fit(self, Y: np.ndarray) -> "MINDy":
        torch.manual_seed(self.seed)
        n = Y.shape[1]
        Yt = torch.as_tensor(Y, dtype=torch.float32)
        y0 = Yt[:-1]
        dy_true = Yt[1:] - y0

        W = torch.zeros((n, n), requires_grad=True)
        torch.nn.init.normal_(W, std=0.05)
        with torch.no_grad():
            W.fill_diagonal_(0.0)
        d_raw = torch.full((n,), -1.0, requires_grad=True)     # D = softplus(d_raw)
        a_raw = torch.full((n,), float(np.log(np.expm1(self.alpha0))), requires_grad=True)

        opt = torch.optim.Adam([W, d_raw, a_raw], lr=self.lr)
        l1_w, l2_w, l1_d, l2_a = self.lam

        for _ in range(self.steps):
            opt.zero_grad()
            Wm = W * (1.0 - torch.eye(n))
            D = _softplus(d_raw) + 1e-4
            a = _softplus(a_raw) + 1e-3
            psi = torch.sigmoid(y0 * a) - 0.5
            dy = (psi @ Wm.T - y0 * D) * self.dt
            loss = torch.mean((dy - dy_true) ** 2)
            loss = (loss
                    + l1_w * Wm.abs().mean()
                    + l2_w * (Wm ** 2).mean()
                    + l1_d * D.abs().mean()
                    + l2_a * ((a - self.alpha0) ** 2).mean())
            loss.backward()
            opt.step()

        with torch.no_grad():
            self.W_ = (W * (1.0 - torch.eye(n))).numpy()
            self.D_ = (_softplus(d_raw) + 1e-4).numpy()
            self.alpha_ = (_softplus(a_raw) + 1e-3).numpy()
        self.fitted_ = True
        return self

    def _delta(self, Y: np.ndarray) -> np.ndarray:
        psi = 1.0 / (1.0 + np.exp(-self.alpha_ * Y)) - 0.5
        return (psi @ self.W_.T - Y * self.D_) * self.dt

    def predict(self, Y: np.ndarray) -> np.ndarray:
        Yhat = np.full_like(Y, np.nan)
        Yhat[1:] = Y[:-1] + self._delta(Y[:-1])
        return Yhat


class MINDyWithHRF(MINDy):
    """NMM with HRF：神经层拟合 MINDy，再用 HRF 卷回 BOLD。"""

    key = "nmm_hrf"
    ppt_label = "NMM w/ HRF"

    def __init__(self, nh: int = 5, tr: float = 0.72, **kw) -> None:
        super().__init__(**kw)
        self.nh = nh
        self.tr = tr

    def fit(self, Y: np.ndarray) -> "MINDyWithHRF":
        n = Y.shape[1]
        self.H_ = np.tile(hrf_basis(self.tr, self.nh), (n, 1))
        self.X_train_ = causal_smooth(Y, span=max(2, self.nh // 2))
        # 状态被平滑过，H 要承担"去平滑"，因此允许负系数
        self.H_ = fit_hrf(self.X_train_, Y, self.nh, self.tr, nonneg=False)
        super().fit(self.X_train_)
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        n = Y.shape[1]
        X = causal_smooth(Y, span=max(2, self.nh // 2))
        Xnext = X[:-1] + self._delta(X[:-1])
        Yhat = np.full_like(Y, np.nan)
        Yhat[1:] = combine_hrf_output(X, Xnext, self.H_)
        return Yhat
