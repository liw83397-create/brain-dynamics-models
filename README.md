# 脑动力学十一种线性 / 非线性模型：可运行实现

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Models](https://img.shields.io/badge/models-11%20families%20%2F%2017%20impls-orange)

把 Nozari et al. (arXiv:2012.12351 / *Nature Biomedical Engineering*) 论文 Methods 里的
11 个模型族，用 Python 各实现一遍，并放在同一套评价体系下比较。

**一个模型族一个文件，互不依赖**，可以只读其中一个、只跑其中一个。

---

## 目录结构

```
brain-dynamics-models/
├── bdm/
│   ├── base.py          DynamicsModel 基类：统一 fit / predict 接口
│   ├── data.py          合成数据生成（线性 VAR 真值 / MINDy 非线性真值）、HRF 卷积
│   ├── metrics.py       R²、残差白度 Q（含随机化阈值）、计时
│   ├── nn_utils.py      深度模型共用的训练循环
│   └── models/
│       ├── m01_linear.py      ①Linear (dense) / Linear (sparse)
│       ├── m02_ar_var.py      ②AR / VAR 系列
│       ├── m03_linear_hrf.py  ③Linear with HRF
│       ├── m04_subspace.py    ④Subspace
│       ├── m05_nmm.py         ⑤NMM / NMM with HRF (MINDy)
│       ├── m06_mlp.py         ⑥DNN (MLP)
│       ├── m07_cnn.py         ⑦DNN (CNN)
│       ├── m08_lstm.py        ⑧LSTM (IIR) / LSTM (FIR)
│       ├── m09_manifold.py    ⑨Manifold
│       ├── m10_mmse.py        ⑩MMSE (pairwise) / MMSE (scalar)
│       ├── m11_zero.py        ⑪Zero（基线）
│       └── __init__.py        FAMILIES 注册表，顺序同 PPT
├── docs/
│   ├── 11_models.md                     十一个模型分别讲了什么（Markdown 源稿）
│   └── 脑动力学十一种模型讲解.docx        同一内容的 Word 报告（排版版，可交付）
├── tools/
│   ├── build_report.py   从零生成上述 Word 报告
│   └── docx_preview.py   把 docx 按真实排版参数渲染成 HTML，用于校对
├── run_all.py           一键训练 + 比较 + 出图
└── results/             comparison_*.csv / .json / .png / .svg
```

---

## 快速开始

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python run_all.py --list                 # 列出 11 个族与 17 个具体实现
.venv/bin/python run_all.py                       # 线性真值数据
.venv/bin/python run_all.py --dataset nmm          # 非线性真值数据
.venv/bin/python run_all.py --both --with-hrf      # 两种数据，并加一层 BOLD 观测
```

输出：控制台对比表 + `results/comparison_<tag>.csv` + `.json` + `.png`（150dpi）+ `.svg`（矢量）。

部分模型可单独跑：

```python
from bdm.data import make_dataset, train_test_split
from bdm.metrics import r2_score, whiteness_test
from bdm.models import SparseAR

sim = make_dataset("linear", n=20, N=1000, seed=0)
Ytr, Yte = train_test_split(sim["Y"], 0.7)

m = SparseAR(d=2, diagonal_lags=True).fit(Ytr)
Yhat = m.predict(Yte)
print("R² =", r2_score(Yte, Yhat).mean())
```

---

## 统一约定

* 数据 `Y` 形状 `(N, n)`：N 个时间点，n 个脑区/通道。
* 所有模型预测**一阶差分** `dy(t) = y(t) - y(t-1)`，再由 `y(t-1) + dy` 得到 `yhat(t)`；
  无法预测的时刻填 `NaN`，指标计算自动跳过。
* 三个指标与论文一致：`r2_score`（分母是常数预测器）、`whiteness_test`
  （Box-Pierce Q + 打乱 100 次的 95% 阈值）、`timer`。

---

## 依赖

* Python 3.13（3.11+ 亦可）
* numpy / scipy / scikit-learn / matplotlib —— 第 1、2、3、4、9、10、11 族只需这些
* torch —— 第 5、6、7、8 族（NMM、MLP、CNN、LSTM）。**没装 torch 时其余模型照常可用**，
  这几族会明确报缺依赖，不会静默失败。

---

## 结果速览（n=20，N=1000，时间序 70/30 切分）

线性真值数据（R² 均值）：Linear 家族 0.446 → MINDy 0.440 → Manifold 0.381 →
Subspace 0.334 → MLP 0.246 → CNN 0.211 → LSTM 0.085~0.162 → Zero −0.090

非线性真值数据：Linear 家族 0.492 → MINDy 0.491 → Subspace 0.481 →
MMSE pairwise 0.469 → MLP 0.403 → Zero 0.383 → LSTM 0.148

结论与论文一致：**在宏观尺度上，线性模型提供了最好的"精度 / 成本"比值；
深度模型更贵但没有更准。** 详见 `docs/11_models.md` 第 13 节，或直接看
`docs/脑动力学十一种模型讲解.docx`（排版好的报告，含两张对比图与全部方程）。

---

## 与论文的差异

本仓库是教学向的最小实现，做了若干明确取舍（EM 换成因果 EMA、N4SID 用 MOESP 形式、
LSTM 用截断 BPTT 等），逐条列在 `docs/11_models.md` 第 14 节。绝对数值不可与论文直接比较，
但定性结论一致。

## 参考

* Nozari A. et al. *Is the brain macroscopically linear? A system identification of resting
  state dynamics.* arXiv:2012.12351
* 官方 MATLAB 实现：`enozari/rest-system-id`（CC BY-NC 4.0，仅限非商业用途）
* MINDy：`singhmf/MINDy`

---

## 引用与许可

* 本仓库是对上述论文 Methods 部分的**独立 Python 实现**，用于学习与教学，**不包含**论文官方代码。
* 论文官方 MATLAB 实现为 CC BY-NC 4.0（仅限非商业用途）。本仓库代码为另写，但思路与公式来源于该论文；
  若用于商业场景，请自行确认许可边界。
* 本仓库**代码**采用 MIT 许可证，见 [`LICENSE`](LICENSE)；论文文本与官方 MATLAB 代码的许可不受本仓库影响。
* 引用信息见 [`CITATION.cff`](CITATION.cff)。
* 若在汇报或文章中引用，建议同时引用原论文：Nozari A. et al., *Nat. Biomed. Eng.* (2024), arXiv:2012.12351。
