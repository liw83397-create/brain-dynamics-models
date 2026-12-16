"""模型 8/11：LSTM (IIR) / LSTM (FIR)——长短期记忆网络。

仍然回答同一个问题：y(t) - y(t-1) = f(历史) + e(t)，只是 f 换成带门控的循环网络。
三个门（遗忘/输入/输出）决定"哪些历史要记住、哪些可以忘"，专门对付长程依赖。

IIR 与 FIR 的区别（论文里最容易被忽略的一处）
--------------------------------------------
* LSTM (IIR)：无限脉冲响应。网络只在 t=0 初始化一次，之后连续往前跑，
  每一步的预测依赖**全部历史**。对应 sequence-to-sequence 用法。
* LSTM (FIR)：有限脉冲响应。每预测一个新时刻就重置一次，只看固定 d 个滞后。
  对应 sequence-to-one 用法。
论文在 fMRI 上两种都用，在 iEEG 上因为历史太长（d=100）主要用 IIR。

实现说明：IIR 的训练用截断 BPTT（每段 100 步、重叠一半），预测时整段一次前向、
状态不重置——这正是它与 FIR 的本质差别。完全按论文那样对整段做单次 BPTT
在普通笔记本上不现实，这是显式取舍。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..nn_utils import batched_predict, train_regressor
from ._nn_base import LaggedNN


class LSTMNet(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int = 32, seq2seq: bool = False):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)
        self.seq2seq = seq2seq

    def forward(self, x):
        out, _ = self.lstm(x)
        if self.seq2seq:
            return self.head(out)          # (B, T, n)
        return self.head(out[:, -1])       # (B, n)


class DNNLSTM(LaggedNN):
    key = "lstm"
    ppt_label = "LSTM (IIR) / LSTM (FIR)"

    def __init__(self, mode: str = "iir", d: int = 2, hidden: int = 16,
                 chunk: int = 120, epochs: int = 300, lr: float = 1e-2,
                 seed: int = 0) -> None:
        if mode not in ("iir", "fir"):
            raise ValueError("mode must be 'iir' or 'fir'")
        super().__init__(d=d, epochs=epochs, lr=lr, seed=seed)
        self.mode = mode
        self.hidden = hidden
        self.chunk = chunk
        self.key = "lstm_iir" if mode == "iir" else "lstm_fir"

    # ---------------- FIR：与 MLP/CNN 完全同一套脚手架 -------------------
    def prepare(self, X: np.ndarray) -> np.ndarray:
        T, nd = X.shape
        n = nd // self.d
        return X.reshape(T, self.d, n)

    def build_net(self, n: int) -> nn.Module:
        return LSTMNet(n, n, self.hidden, seq2seq=False)

    # ---------------- IIR：整段序列，状态不重置 --------------------------
    def fit(self, Y: np.ndarray) -> "DNNLSTM":
        if self.mode == "fir":
            return super().fit(Y)

        n = Y.shape[1]
        seq = Y[None, :, :]                       # (1, N, n)
        dy = np.diff(Y, axis=0)[None, :, :]       # (1, N-1, n)
        # 截断 BPTT：切成重叠片段，每段当作一个训练样本
        step = max(self.chunk // 2, 1)
        Xs, Ys = [], []
        for s in range(0, seq.shape[1] - self.chunk, step):
            seg = seq[:, s: s + self.chunk, :]
            Xs.append(seg[:, :-1, :])
            Ys.append(dy[:, s: s + self.chunk - 1, :])
        if not Xs:                                # 序列太短就整段用
            Xs, Ys = [seq[:, :-1, :]], [dy]

        self.net_ = LSTMNet(n, n, self.hidden, seq2seq=True)
        Xcat = np.concatenate(Xs, axis=0)
        Ycat = np.concatenate(Ys, axis=0)

        torch.manual_seed(self.seed)
        self.net_.train()
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        Xt = torch.as_tensor(Xcat, dtype=torch.float32)
        Yt = torch.as_tensor(Ycat, dtype=torch.float32)
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_fn(self.net_(Xt), Yt)
            loss.backward()
            opt.step()
        self.net_.eval()
        self.fitted_ = True
        return self

    def predict(self, Y: np.ndarray) -> np.ndarray:
        if self.mode == "fir":
            return super().predict(Y)
        n = Y.shape[1]
        seq = torch.as_tensor(Y[None, :-1, :], dtype=torch.float32)
        with torch.no_grad():
            dy = self.net_(seq).numpy()[0]
        Yhat = np.full_like(Y, np.nan)
        Yhat[1:] = Y[:-1] + dy
        return Yhat
