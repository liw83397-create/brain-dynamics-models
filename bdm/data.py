"""合成数据：自己造一套"已知真值"的脑动力学数据，用来验证十一个模型。

为什么不用真实 fMRI？
真实数据需要 HCP/RAM 数据集（数百 GB、需申请），而且没有真值，无法判断模型
到底学对了没有。这里用已知 W 的线性系统 / 已知 MINDy 非线性系统造数据，
可以同时检验"拟合得好不好"和"连接矩阵估得准不准"。

两个生成器对应用户 PPT 里的两类情况：
* ``simulate_linear`` —— 底层真是线性的，预期线性模型胜出；
* ``simulate_nmm``    —— 底层是非线性神经质量模型，预期非线性模型有优势。
"""

from __future__ import annotations

import numpy as np


def hrf_basis(tr: float = 0.72, n_taps: int = 8, peak: float = 6.0,
              undershoot: float = 16.0, ratio: float = 1.0 / 6.0) -> np.ndarray:
    """双 gamma 血流动力学响应函数，按 TR 采样为 FIR 系数。

    h(t) = Gamma(a1) - ratio * Gamma(a2)，a1=6 -> 峰值约 5s，a2=16 -> 负向回弹，
    这是 SPM 的经典参数化。返回长度 n_taps 的系数，归一化到和为 1。

    取 8 个 tap（TR=0.72 时覆盖 5.7s），才能包住 HRF 的峰。
    """
    from scipy.stats import gamma

    t = np.arange(n_taps) * tr
    h = gamma.pdf(t, peak) - ratio * gamma.pdf(t, undershoot)
    if h.sum() <= 0:
        return np.r_[1.0, np.zeros(n_taps - 1)]
    return h / h.sum()


def convolve_hrf(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """沿时间轴做因果卷积（每个通道用同一个 h）。"""
    N, n = x.shape
    out = np.zeros_like(x)
    for k, hk in enumerate(h):
        if k == 0:
            out += hk * x
        else:
            out[k:] += hk * x[:-k]
    return out


def causal_smooth(Y: np.ndarray, span: int = 4) -> np.ndarray:
    """因果指数平滑（EMA），用来近似"神经状态"估计。

    为什么不用 FIR 反卷积：HRF 是低通滤波器且第一个抽头接近 0，它的严格逆滤波器
    增益会上千倍，数值上必然崩。工程上可行、且严格因果的做法是用 EMA 压掉观测
    噪声，得到神经状态的近似——这也是 HRF 建模在实际数据里的真实价值。

    参数 span 越大越平滑，滞后越多；alpha = 2/(span+1)。
    """
    from scipy.signal import lfilter

    alpha = 2.0 / (span + 1.0)
    return lfilter([alpha], [1.0, -(1.0 - alpha)], Y, axis=0)


def _spectral_scale(W: np.ndarray, dt: float, target: float) -> np.ndarray:
    """把离散系统 y(t) = (I + dt*W) y(t-1) 的谱半径缩放到 target。

    注意必须缩放整个 (I + dt*W) 而不是只缩放 W，否则 I 那一项没被缩放，
    谱半径会跑偏，仿真直接发散。
    """
    n = W.shape[0]
    A = np.eye(n) + dt * W
    r = max(abs(np.linalg.eigvals(A)))
    if r <= 0:
        return W
    A = A * (target / r)
    return (A - np.eye(n)) / dt


def simulate_linear(
    n: int = 20,
    N: int = 1000,
    density: float = 0.25,
    spectral_radius: float = 0.9,
    noise: float = 0.15,
    dt: float = 1.0,
    seed: int = 0,
) -> dict:
    """VAR(1) 线性系统：dy(t) = W y(t-1) + e(t)，即论文 Eq.(5)。"""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(n, n)) * (rng.random((n, n)) < density)
    np.fill_diagonal(W, 0.0)
    W = _spectral_scale(W, dt, spectral_radius)

    y = np.zeros((N, n))
    y[0] = rng.normal(size=n)
    e = rng.normal(scale=noise, size=(N, n))
    for t in range(1, N):
        y[t] = y[t - 1] + y[t - 1] @ W.T + e[t]
    return {"Y": y, "W_true": W, "kind": "linear", "dt": dt}


def simulate_nmm(
    n: int = 20,
    N: int = 1000,
    density: float = 0.25,
    alpha: float = 1.0,
    damping: float = 0.35,
    noise: float = 0.15,
    dt: float = 1.0,
    seed: int = 1,
) -> dict:
    """MINDy 神经质量模型：dy = (W psi_alpha(y) - D y) * dt + e。

    psi_alpha(z) = 1 / (1 + exp(-alpha*z)) - 1/2，是论文 Eq.(9)/Table 1 里的
    sigmoid 非线性。D 为对角阻尼。
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(n, n)) * (rng.random((n, n)) < density)
    np.fill_diagonal(W, 0.0)
    # 小 n + 稀疏时随机矩阵可能是幂零阵（谱半径恰为 0），此时按谱半径缩放会 0 除。
    radius = float(np.abs(np.linalg.eigvals(W)).max()) if n > 0 else 0.0
    if radius > 1e-12:
        W *= 0.8 / radius
    else:
        fro = float(np.linalg.norm(W))
        if fro > 1e-12:
            W *= 0.8 / fro
    D = np.abs(rng.normal(damping, 0.05, size=n))

    def psi(z):
        return 1.0 / (1.0 + np.exp(-alpha * z)) - 0.5

    y = np.zeros((N, n))
    y[0] = rng.normal(scale=0.5, size=n)
    for t in range(1, N):
        dy = (psi(y[t - 1]) @ W.T - y[t - 1] * D) * dt
        y[t] = y[t - 1] + dy + rng.normal(scale=noise, size=n)
        if not np.isfinite(y[t]).all() or np.abs(y[t]).max() > 50:
            y[t] = y[t - 1]
    return {"Y": y, "W_true": W, "D_true": D, "alpha": alpha, "kind": "nmm", "dt": dt}


def standardize(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按通道去均值、除以标准差。返回 (Y_scaled, mean, std)。"""
    mu = Y.mean(axis=0)
    sd = Y.std(axis=0)
    sd[sd == 0] = 1.0
    return (Y - mu) / sd, mu, sd


def make_dataset(
    kind: str = "linear",
    n: int = 20,
    N: int = 1000,
    seed: int = 0,
    with_hrf: bool = False,
    standardize_output: bool = True,
) -> dict:
    """生成一份可直接喂给所有模型的数据集。

    with_hrf=True 时，把神经层面的 x 再过一遍 HRF，模拟 fMRI 的 BOLD 观测，
    这样 Linear w/ HRF 与 NMM w/ HRF 才对应得上真实使用场景。
    """
    if kind == "linear":
        sim = simulate_linear(n=n, N=N, seed=seed)
    elif kind == "nmm":
        sim = simulate_nmm(n=n, N=N, seed=seed)
    else:
        raise ValueError(f"unknown kind: {kind}")

    x = sim["Y"]
    Y = convolve_hrf(x, hrf_basis()) if with_hrf else x
    if standardize_output:
        Y, mu, sd = standardize(Y)
    sim["Y"] = Y
    sim["X_true"] = x
    sim["with_hrf"] = with_hrf
    return sim


def train_test_split(Y: np.ndarray, train_frac: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """时间顺序切分，不做随机打乱（时序数据打乱会泄漏未来信息）。"""
    k = int(len(Y) * train_frac)
    return Y[:k], Y[k:]
