"""
PPT에 넣는 그림 (plot_results.py, plot_exp3.py와 같은 결과를 슬라이드용으로 크게 다시 그린다)

- 글자는 크게, 검은색으로. 그림 아래 작은 설명 글은 넣지 않는다
- 저장된 csv·history만 읽는다 (실험을 새로 돌리지 않음)
- 크기: 슬라이드(1920 × 1080)의 픽셀 기준. px(26)은 슬라이드에서 26px 글자

실행: python plot_ppt.py
저장: results/figures/ppt/*.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from exp_hyper import C1_WIDE, C2_WIDE, C_VALUES, EXP_NAME, SWEEPS, W_VALUES_B, cond_name
from exp_particles import N_LIST
from exp_runner import load_history
from plot_exp3 import C_FINAL, DEFAULT, FINAL, HEAT, stats_from_history, table_from_csv
from plot_functions import local_minima
from plot_results import C_LDIW, C_W04, C_W05, C_W09, FLOOR, exp2_series
from pso_core import FUNCTIONS, SUCCESS_THRESHOLD

OUT = os.path.join("results", "figures", "ppt")
FUNCS = ["sphere", "rastrigin", "ackley"]
NAMES = {"sphere": "Sphere", "rastrigin": "Rastrigin", "ackley": "Ackley"}
INK, GRID = "#111111", "#dddddd"


def px(v):
    return v * 0.72            # figsize 1인치 = 슬라이드 100px


def new(w, h, rows=1, cols=1, **kw):
    return plt.subplots(rows, cols, figsize=(w / 100, h / 100), dpi=150, **kw)


_have = {f.name for f in fm.fontManager.ttflist}
_font = [n for n in ("Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP") if n in _have]
plt.rcParams.update({
    "font.family": _font[:1] + ["DejaVu Sans"], "axes.unicode_minus": False, "font.size": px(26),
    "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlesize": px(32), "axes.labelsize": px(28),
    "xtick.labelsize": px(26), "ytick.labelsize": px(26), "legend.fontsize": px(27), "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white",
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  저장: {path}")


def functions():
    fig = plt.figure(figsize=(17.6, 6.3), dpi=150)
    for k, name in enumerate(FUNCS):
        f, (lb, ub) = FUNCTIONS[name]["f"], FUNCTIONS[name]["bounds"]
        g = np.linspace(lb, ub, 161)
        XX, YY = np.meshgrid(g, g)
        Z = f(np.column_stack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
        ax = fig.add_axes([0.02 + k * 0.33, 0.47, 0.29, 0.52], projection="3d")
        ax.plot_surface(XX, YY, Z, cmap="Blues_r", rcount=120, ccount=120, linewidth=0, antialiased=False)
        ax.view_init(elev=30, azim=-55)
        ax.set_box_aspect((1, 1, 0.6), zoom=1.35)
        ax.set_axis_off()
        x = np.linspace(lb, ub, 2001)
        y = f(np.column_stack([x, np.zeros_like(x)]))
        ax = fig.add_axes([0.045 + k * 0.33, 0.09, 0.27, 0.36])
        ax.plot(x, y, color=C_LDIW, linewidth=3)
        fake = [i for i in local_minima(x, y) if abs(x[i]) > 0.1]
        ax.plot(x[fake], y[fake], "v", color=C_W04, markersize=13, label="가짜 바닥")
        ax.plot(0, 0, "o", color=C_W05, markersize=16, label="진짜 바닥", clip_on=False, zorder=5)
        ax.set_ylim(-0.04 * y.max(), y.max() * 1.05)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.locator_params(axis="y", nbins=3)
        grid(ax)
    save(fig, "functions.png")


def rounds():
    fig, ax = new(1120, 640)
    for cond, label, color, ls in [("fixed_w0.5_r2000", "기본값 (ω 0.5)", C_W05, "-"),
                                   ("fixed_w0.9_r2000", "ω 0.9", C_W09, "--")]:
        ok = (load_history("exp2_ldiw", cond, "rastrigin") < SUCCESS_THRESHOLD).sum(axis=0)
        ax.plot(np.arange(len(ok)), ok, color=color, linestyle=ls, linewidth=5, label=label)
    ax.set_xlim(0, 2000)
    ax.set_ylim(0, 105)
    ax.set_xlabel("라운드")
    ax.set_ylabel("Rastrigin 성공 수 (100번 중)")
    ax.legend(loc="lower right")
    grid(ax)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.97, bottom=0.14)
    save(fig, "rounds.png")


def error(T=200):
    fig, axes = new(1760, 640, 1, 3, sharey=True)
    for ax, func in zip(axes, FUNCS):
        for (_, cond, color, ls), label in zip(exp2_series(T), ["LDIW", "ω 0.4", "ω 0.5 (기본값)", "ω 0.9"]):
            med = np.median(np.maximum(load_history("exp2_ldiw", cond, func)[:, :T + 1], FLOOR), axis=0)
            ax.plot(np.arange(T + 1), med, color=color, linestyle=ls, linewidth=5, label=label)
        ax.axhline(SUCCESS_THRESHOLD, color=INK, linewidth=2, linestyle=(0, (2, 3)))
        ax.set_yscale("log")
        ax.set_ylim(FLOOR / 3, 1e2)
        ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1], ["1e-16", "1e-12", "1e-8", "1e-4", "1"])
        ax.minorticks_off()
        ax.set_xlim(0, T)
        ax.set_xticks([0, 50, 100, 150, 200])
        ax.set_title(NAMES[func])
        ax.set_xlabel("라운드")
        grid(ax)
    axes[0].set_ylabel("오차 f(gbest) 중앙값")
    axes[0].text(T, SUCCESS_THRESHOLD * 2.5, "성공 기준", fontsize=px(26), ha="right")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, handlelength=2.6)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.82, bottom=0.13, wspace=0.07)
    save(fig, "error.png")


def sweep(tab):
    fig, axes = new(1760, 660, 2, 3, sharey="row")
    style = {"sphere": (C_LDIW, "-", "o"), "rastrigin": (C_W04, "-", "s"), "ackley": (INK, "--", "^")}
    for j, key in enumerate(("w", "c1", "c2")):
        xs = SWEEPS[key]
        names = [cond_name(**dict(zip(("w", "c1", "c2"), DEFAULT), **{key: v})) for v in xs]
        ax = axes[0, j]
        ys = [tab[n, "rastrigin"][0] for n in names]
        ax.plot(xs, ys, color=C_W04, marker="s", markersize=11, linewidth=4, clip_on=False)
        for x, y in zip(xs, ys):
            ax.annotate(str(y), (x, y), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=px(24))
        ax.set_ylim(40, 116)
        ax.set_yticks([40, 60, 80, 100])
        ax.set_title({"w": "ω"}.get(key, key))
        grid(ax)
        ax = axes[1, j]
        for func in FUNCS:
            c, ls, mk = style[func]
            ax.plot(xs, [tab[n, func][1] for n in names], color=c, linestyle=ls, marker=mk, markersize=10,
                    linewidth=4, label=NAMES[func])
        ax.set_yscale("log")
        ax.set_ylim(4, 1500)
        ax.set_yticks([10, 100, 1000], ["10", "100", "1000"])
        ax.minorticks_off()
        grid(ax)
        for a in axes[:, j]:
            a.set_xticks(xs)
        axes[0, j].tick_params(labelbottom=False)
    axes[0, 0].set_ylabel("Rastrigin\n성공 수")
    axes[1, 0].set_ylabel("성공까지\n평균 라운드")
    axes[1, 1].legend(loc="upper center", ncol=3, columnspacing=1.0, handlelength=1.5, handletextpad=0.4)
    fig.align_ylabels(axes[:, 0])
    fig.subplots_adjust(left=0.085, right=0.985, top=0.925, bottom=0.075, hspace=0.12, wspace=0.07)
    save(fig, "sweep.png")


def heat(ax, M, xs, ys, xlabel, ylabel, title, box, size):
    ax.pcolormesh(np.arange(len(xs) + 1), np.arange(len(ys) + 1), M, cmap=HEAT, vmin=0, vmax=100,
                  edgecolors="white", linewidth=3)
    for i in range(len(ys)):
        for j in range(len(xs)):
            ax.text(j + 0.5, i + 0.5, str(M[i][j]), ha="center", va="center", fontsize=px(size),
                    color="white" if M[i][j] >= 55 else INK)
    ax.add_patch(Rectangle((xs.index(box[0]) + 0.05, ys.index(box[1]) + 0.05), 0.9, 0.9, fill=False,
                           edgecolor="#f2a600", linewidth=5))
    ax.set_xticks(np.arange(len(xs)) + 0.5, [f"{v:.1f}" for v in xs])
    ax.set_yticks(np.arange(len(ys)) + 0.5, [f"{v:.1f}" for v in ys])
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=10)


def heats(tab):
    M = [[tab[cond_name(0.5, c1, c2), "rastrigin"][0] for c1 in C_VALUES] for c2 in C_VALUES]
    fig, ax = new(960, 720)
    heat(ax, M, C_VALUES, C_VALUES, "c1", "c2", "Rastrigin 성공 수", (1.5, 1.5), 34)
    fig.subplots_adjust(left=0.12, right=0.99, top=0.91, bottom=0.13)
    save(fig, "heat_c1c2.png")
    for name, xs, ys, to, xl, yl, box, size in [
            ("heat_wide.png", C1_WIDE, [c for c in C2_WIDE if c > 0], lambda x, y: (0.5, x, y), "c1", "c2", (1.5, 1.5), 25),
            ("heat_wc.png", W_VALUES_B, C_VALUES, lambda x, y: (x, y, y), "ω", "c (c1 = c2)", (0.5, 1.5), 32)]:
        fig, axes = new(1760, 540, 1, 3)
        for k, (ax, func) in enumerate(zip(axes, FUNCS)):
            M = [[tab[cond_name(*to(x, y)), func][0] for x in xs] for y in ys]
            heat(ax, M, xs, ys, xl, yl if k == 0 else "", NAMES[func], box, size)
        fig.subplots_adjust(left=0.065, right=0.995, top=0.89, bottom=0.17, wspace=0.13)
        save(fig, name)


def particles():
    from exp_particles import EXP_NAME as EXP_P, SAME_ROUNDS
    from exp_particles import cond_name as p_name
    xs = np.arange(len(N_LIST))
    fig, axes = new(1760, 560, 1, 2)
    for label, combo, color, ls, mk, off in [("기본값", DEFAULT, C_W05, "--", "s", (20, -20)),
                                             ("최종 조합", FINAL, C_FINAL, "-", "o", (-20, 8))]:
        S = {f: [stats_from_history(EXP_P, p_name(*combo, n), f, SAME_ROUNDS) for n in N_LIST] for f in FUNCS}
        y = [s[0] for s in S["rastrigin"]]
        axes[0].plot(xs, y, color=color, linestyle=ls, marker=mk, markersize=14, linewidth=5, label=label)
        for i, v in enumerate(y):
            if v < 100:
                axes[0].annotate(str(v), (xs[i], v), xytext=off, textcoords="offset points", ha="center", fontsize=px(26))
        ok = [i for i in range(len(xs)) if all(S[f][i][0] == 100 for f in FUNCS)]
        ev = [np.mean([S[f][i][1] for f in FUNCS]) * N_LIST[i] for i in ok]
        axes[1].plot(xs[ok], ev, color=color, linestyle=ls, marker=mk, markersize=14, linewidth=5, label=label)
    axes[0].set_ylim(0, 108)
    axes[0].set_title("Rastrigin 성공 수")
    axes[1].set_ylim(0, 8000)
    axes[1].set_yticks([0, 2000, 4000, 6000, 8000])
    axes[1].set_title("평균 계산 횟수 (세 함수 모두 100/100인 경우)")
    for ax in axes:
        ax.set_xticks(xs, [str(n) for n in N_LIST])
        ax.set_xlim(-0.8, len(xs) - 0.6)
        ax.set_xlabel("입자 수")
        grid(ax)
    axes[0].legend(loc="lower right")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.91, bottom=0.16, wspace=0.15)
    save(fig, "particles.png")


def summary():
    rows = [("기본값", EXP_NAME, cond_name(*DEFAULT), C_W05), ("ω 0.9", EXP_NAME, cond_name(0.9, 1.5, 1.5), C_W09),
            ("LDIW", "exp2_ldiw", "ldiw_r200", C_LDIW), ("최종 조합", EXP_NAME, cond_name(*FINAL), C_FINAL)]
    succ, rnd = [], []
    for _, exp, name, _ in rows:
        T = load_history(exp, name, "sphere").shape[1] - 1
        s = {f: stats_from_history(exp, name, f, T) for f in FUNCS}
        assert s["sphere"][0] == s["ackley"][0] == 100
        succ.append(s["rastrigin"][0])
        rnd.append(np.mean([s[f][1] for f in FUNCS]))
    y = np.arange(4)[::-1]
    fig, axes = new(1760, 520, 1, 2, sharey=True)
    for ax, v, fmt, t in [(axes[0], succ, "{:d}", "Rastrigin 성공 수 (100번 중)"),
                          (axes[1], rnd, "{:.1f}", "성공까지 평균 라운드 (세 함수)")]:
        ax.barh(y, v, height=0.55, color=[r[3] for r in rows])
        for a, b in zip(y, v):
            ax.annotate(fmt.format(b), (b, a), xytext=(9, 0), textcoords="offset points", va="center", fontsize=px(32))
        ax.set_xlim(0, max(v) * 1.17)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(t, loc="left")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=px(32))
    fig.subplots_adjust(left=0.095, right=0.99, top=0.89, bottom=0.03, wspace=0.06)
    save(fig, "summary.png")


if __name__ == "__main__":
    tab = table_from_csv(EXP_NAME)
    functions()
    rounds()
    error()
    sweep(tab)
    heats(tab)
    particles()
    summary()
