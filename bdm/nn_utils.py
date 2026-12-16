"""深度模型（MLP / CNN / LSTM / MINDy）共用的训练循环。

三个深度学习模型结构不同，但训练方式一致：Adam + 早停 + 固定随机种子。
抽出来是为了让每个模型文件只关心自己的网络结构，不重复写训练代码。
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 0) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_regressor(
    model: nn.Module,
    Xtr: np.ndarray,
    Ytr: np.ndarray,
    *,
    epochs: int = 300,
    lr: float = 1e-2,
    batch_size: int = 64,
    weight_decay: float = 1e-4,
    patience: int = 40,
    seed: int = 0,
    verbose: bool = False,
) -> nn.Module:
    """标准回归训练：Adam + 全量小批量 + 按训练损失早停。"""
    set_seed(seed)
    X = torch.as_tensor(Xtr, dtype=torch.float32)
    Y = torch.as_tensor(Ytr, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best = (np.inf, copy.deepcopy(model.state_dict()))
    stale = 0
    N = len(X)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for s in range(0, N, batch_size):
            idx = perm[s: s + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), Y[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            cur = float(loss_fn(model(X), Y))
        if cur < best[0] - 1e-7:
            best = (cur, copy.deepcopy(model.state_dict()))
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
        if verbose and ep % 50 == 0:
            print(f"    epoch {ep:3d}  train MSE {cur:.6f}")

    model.load_state_dict(best[1])
    model.eval()
    return model


@torch.no_grad()
def batched_predict(model: nn.Module, X: np.ndarray, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        out.append(model(torch.as_tensor(X[s: s + batch], dtype=torch.float32)).numpy())
    return np.vstack(out) if out else np.zeros((0, 0))
