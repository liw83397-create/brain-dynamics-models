"""一键训练并比较十一个模型。

用法
----
    .venv/bin/python run_all.py                    # 默认：线性真值数据
    .venv/bin/python run_all.py --dataset nmm      # 非线性（MINDy）真值数据
    .venv/bin/python run_all.py --both             # 两种数据都跑，各出一张表
    .venv/bin/python run_all.py --with-hrf         # 加一层 BOLD 观测（HRF 卷积）

输出
----
results/comparison_<dataset>.csv    逐行结果
results/comparison_<dataset>.json   同上，给文档生成用
results/comparison_<dataset>.png    R^2 条形图 + 耗时散点图
"""

from __future__ import annotations

import argparse
import csv
import json
import traceback
from pathlib import Path

import numpy as np

from bdm.data import make_dataset, train_test_split
from bdm.metrics import r2_score, timer, whiteness_test
from bdm.models import FAMILIES


def evaluate(model, Ytr: np.ndarray, Yte: np.ndarray) -> dict:
    with timer() as t_fit:
        model.fit(Ytr)
    with timer() as t_pred:
        Yhat = model.predict(Yte)

    r2 = r2_score(Yte, Yhat)
    valid = ~np.isnan(Yhat).any(axis=1)
    resid = (Yte - Yhat)[valid]
    wh = whiteness_test(resid) if valid.sum() > 20 else {"p_value": np.nan, "Q": np.nan}

    return {
        "r2_mean": float(np.nanmean(r2)),
        "r2_median": float(np.nanmedian(r2)),
        "r2_min": float(np.nanmin(r2)),
        "r2_max": float(np.nanmax(r2)),
        "whiteness_p": float(wh.get("p_value", np.nan)),
        "q_stat": float(wh.get("Q", np.nan)),
        "fit_seconds": round(t_fit["seconds"], 3),
        "pred_seconds": round(t_pred["seconds"], 3),
        "total_seconds": round(t_fit["seconds"] + t_pred["seconds"], 3),
    }


def run_dataset(kind: str, args, outdir: Path) -> list[dict]:
    sim = make_dataset(kind=kind, n=args.n, N=args.N, seed=args.seed,
                       with_hrf=args.with_hrf)
    Ytr, Yte = train_test_split(sim["Y"], train_frac=args.train_frac)
    tag = f"{kind}{'_hrf' if args.with_hrf else ''}"
    print(f"\n{'=' * 78}")
    print(f"数据集 {tag}: n={args.n} 脑区, N={args.N} 时间点, "
          f"训练 {len(Ytr)} / 测试 {len(Yte)}")
    print(f"{'=' * 78}")

    rows: list[dict] = []
    for fam in FAMILIES:
        for label, make in fam["factory"]:
            model = make()
            print(f"  [{fam['no']:2d}] {label:22s}", end="", flush=True)
            try:
                m = evaluate(model, Ytr, Yte)
                status = "ok"
                print(f"  R2={m['r2_mean']:+.3f}  白度p={m['whiteness_p']:.3f}  "
                      f"{m['total_seconds']:6.2f}s")
            except Exception as exc:  # 单个模型失败不影响整体
                m = {k: np.nan for k in ("r2_mean", "r2_median", "r2_min", "r2_max",
                                         "whiteness_p", "q_stat", "fit_seconds",
                                         "pred_seconds", "total_seconds")}
                status = f"失败: {type(exc).__name__}: {exc}"
                print(f"  {status}")
                traceback.print_exc()
            rows.append({
                "no": fam["no"], "family": fam["name"], "variant": label,
                "nature": fam["nature"], "status": status, **m,
            })

    # ---- 落盘 ----
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / f"comparison_{tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (outdir / f"comparison_{tag}.json").write_text(
        json.dumps({"dataset": tag, "config": vars(args), "rows": rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    print_table(rows, tag)
    try:
        plot(rows, outdir / f"comparison_{tag}.png", tag)
    except Exception as exc:
        print(f"(绘图跳过: {exc})")
    print(f"\n已写出 {csv_path}")
    return rows


def print_table(rows: list[dict], tag: str) -> None:
    ok = [r for r in rows if r["status"] == "ok"]
    ok.sort(key=lambda r: -r["r2_mean"])
    print(f"\n{tag} 结果（按平均 R^2 排序）")
    print(f"{'族':>3} {'模型':<24}{'性质':<8}{'R2均值':>9}{'白度p':>8}{'耗时s':>9}")
    print("-" * 66)
    for r in ok:
        print(f"{r['no']:>3} {r['variant']:<24}{r['nature']:<8}"
              f"{r['r2_mean']:>9.3f}{r['whiteness_p']:>8.3f}{r['total_seconds']:>9.2f}")
    failed = [r for r in rows if r["status"] != "ok"]
    if failed:
        print(f"\n失败 {len(failed)} 个: " + ", ".join(r["variant"] for r in failed))


def plot(rows: list[dict], path: Path, tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 中文字体：macOS 自带 PingFang / Heiti，逐个探测，找不到就退回 DejaVu
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("PingFang SC", "Heiti SC", "Songti SC", "Arial Unicode MS"):
        if cand in installed:
            plt.rcParams["font.sans-serif"] = [cand, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False

    ok = [r for r in rows if r["status"] == "ok"]
    ok.sort(key=lambda r: r["r2_mean"])
    labels = [f"{r['no']}. {r['variant']}" for r in ok]
    colors = {"线性": "#3b7dd8", "非线性": "#d97a2b", "深度学习": "#7a5bd0", "基线": "#8a8a8a"}
    cs = [colors.get(r["nature"], "#8a8a8a") for r in ok]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].barh(labels, [r["r2_mean"] for r in ok], color=cs, height=0.65)
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_xlabel("mean R^2 (test)")
    axes[0].set_title(f"预测能力 — {tag}")
    for i, r in enumerate(ok):
        axes[0].text(max(r["r2_mean"], 0) + 0.01, i, f"{r['r2_mean']:.2f}",
                     va="center", fontsize=8)

    axes[1].scatter([r["total_seconds"] for r in ok],
                    [r["r2_mean"] for r in ok], c=cs, s=45)
    for r in ok:
        axes[1].annotate(f"{r['no']}", (r["total_seconds"], r["r2_mean"]),
                         fontsize=8, xytext=(4, 3), textcoords="offset points")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("耗时 (s, log)")
    axes[1].set_ylabel("mean R^2")
    axes[1].set_title("精度 — 复杂度权衡")
    axes[1].grid(alpha=0.3)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    axes[0].legend(handles, colors.keys(), loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    fig.savefig(path.with_suffix(".svg"))  # 矢量版，便于在 GitHub 上直接预览
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="十一个脑动力学模型的实现与比较")
    ap.add_argument("--dataset", default="linear", choices=["linear", "nmm"])
    ap.add_argument("--both", action="store_true", help="两种真值数据都跑")
    ap.add_argument("--with-hrf", action="store_true", help="观测前加 HRF 卷积")
    ap.add_argument("--n", type=int, default=20, help="脑区数")
    ap.add_argument("--N", type=int, default=1000, help="时间点数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--list", action="store_true", help="只打印模型清单")
    args = ap.parse_args()

    if args.list:
        for fam in FAMILIES:
            variants = " / ".join(v for v, _ in fam["factory"])
            print(f"{fam['no']:2d}. {fam['name']:<32} [{fam['nature']}]\n    {variants}")
        return

    outdir = Path(args.outdir)
    kinds = ["linear", "nmm"] if args.both else [args.dataset]
    for kind in kinds:
        run_dataset(kind, args, outdir)


if __name__ == "__main__":
    main()
