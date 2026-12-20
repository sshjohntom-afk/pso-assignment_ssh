"""
결과 그래프 (csv·history를 읽어서 그림만 그린다. 실험을 새로 돌리지 않는다.)

실행: python plot_results.py
저장: results/figures/*.png

그림 글자는 한글 폰트 문제를 피하려고 영어로 둔다.
오차 = f(gbest(t)) (f* = 0). 0이나 1e-16보다 작은 값은 1e-16 바닥에 그린다 (로그 축).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exp_runner import load_history
from pso_core import SUCCESS_THRESHOLD

FIG_DIR = os.path.join("results", "figures")
FUNCS = ["sphere", "rastrigin", "ackley"]
FUNC_TITLES = {"sphere": "Sphere", "rastrigin": "Rastrigin", "ackley": "Ackley"}
FLOOR = 1e-16

# 색 (categorical 앞 4칸 + LDIW Iter_max용 파란 단계 5개, 검증 통과한 조합)
C_LDIW, C_W04, C_W05, C_W09 = "#257de0", "#f47230", "#00b894", "#f2a600"
BLUE_STEPS = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 160, "savefig.facecolor": "white",
})


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  저장: {path}")


def exp2_series(T):
    """Iter_max = T 비교에 쓰는 4개 선: (이름, 조건, 색, 선 모양)."""
    return [
        (f"LDIW 0.9→0.4 (Iter_max={T})", f"ldiw_r{T}", C_LDIW, "-"),
        ("Fixed ω=0.4", "fixed_w0.4_r2000", C_W04, "--"),
        ("Fixed ω=0.5", "fixed_w0.5_r2000", C_W05, "-."),
        ("Fixed ω=0.9", "fixed_w0.9_r2000", C_W09, ":"),
    ]


def plot_exp2_error(T=200):
    """과제 필수: 같은 라운드 범위에서 LDIW vs 고정 ω 오차 그래프 (중앙값 + 25~75% 범위)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, func in zip(axes, FUNCS):
        for label, cond, color, ls in exp2_series(T):
            H = np.maximum(load_history("exp2_ldiw", cond, func)[:, :T + 1], FLOOR)
            t = np.arange(H.shape[1])
            med = np.median(H, axis=0)
            q1, q3 = np.percentile(H, [25, 75], axis=0)
            ax.fill_between(t, q1, q3, color=color, alpha=0.12, linewidth=0)
            ax.plot(t, med, color=color, linestyle=ls, linewidth=2, label=label)
        ax.axhline(SUCCESS_THRESHOLD, color=INK2, linewidth=0.8, linestyle=(0, (2, 3)))
        ax.text(T, SUCCESS_THRESHOLD * 3, "success threshold 1e-4", color=INK2, fontsize=8, ha="right")
        ax.set_yscale("log")
        ax.set_ylim(FLOOR / 3, 1e2)
        ax.set_xlim(0, T)
        ax.set_title(FUNC_TITLES[func])
        ax.set_xlabel("Iteration")
        _style(ax)
    axes[0].set_ylabel("Error  f(gbest(t))  (median, band = 25–75%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.04, f"100 runs (seed 0–99) each. Values ≤ {FLOOR:g} (incl. exact 0) drawn at {FLOOR:g}.",
             ha="center", color=INK2, fontsize=8)
    _save(fig, f"exp2_error_iter{T}.png")


def plot_exp2_success(T=200):
    """같은 범위에서 라운드별 누적 성공률 (f < 1e-4에 도달한 run의 비율)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, func in zip(axes, FUNCS):
        for label, cond, color, ls in exp2_series(T):
            H = load_history("exp2_ldiw", cond, func)[:, :T + 1]
            rate = np.mean(H < SUCCESS_THRESHOLD, axis=0) * 100
            ax.plot(np.arange(len(rate)), rate, color=color, linestyle=ls, linewidth=2, label=label)
        ax.set_ylim(-3, 103)
        ax.set_xlim(0, T)
        ax.set_title(FUNC_TITLES[func])
        ax.set_xlabel("Iteration")
        _style(ax)
    axes[0].set_ylabel("Runs reached f < 1e-4 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.09))
    _save(fig, f"exp2_success_iter{T}.png")


def plot_ldiw_itermax(iter_maxes=(50, 100, 200, 500, 2000)):
    """LDIW의 Iter_max별 누적 성공률. 진할수록 Iter_max가 길다. 회색 점선은 고정 ω=0.5 참고선."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, func in zip(axes, FUNCS):
        for T, color in zip(iter_maxes, BLUE_STEPS):
            H = load_history("exp2_ldiw", f"ldiw_r{T}", func)
            rate = np.mean(H < SUCCESS_THRESHOLD, axis=0) * 100
            ax.plot(np.arange(1, len(rate)), rate[1:], color=color, linewidth=2, label=f"LDIW Iter_max={T}")
        H = load_history("exp2_ldiw", "fixed_w0.5_r2000", func)
        rate = np.mean(H < SUCCESS_THRESHOLD, axis=0) * 100
        ax.plot(np.arange(1, len(rate)), rate[1:], color=INK2, linewidth=1.2, linestyle="--", label="Fixed ω=0.5 (ref.)")
        ax.set_xscale("log")
        ax.set_xlim(1, 2000)
        ax.set_ylim(-3, 103)
        ax.set_title(FUNC_TITLES[func])
        ax.set_xlabel("Iteration (log scale)")
        _style(ax)
    axes[0].set_ylabel("Runs reached f < 1e-4 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.09))
    _save(fig, "exp2_ldiw_itermax_success.png")


if __name__ == "__main__":
    print("그래프 그리는 중...")
    plot_exp2_error(200)
    plot_exp2_success(200)
    plot_ldiw_itermax()
