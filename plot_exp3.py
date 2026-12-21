"""
실험 3 그림 + 마지막 비교 그림 (csv·history를 읽어서 그림만 그린다. 실험을 새로 돌리지 않는다.)

만드는 그림 (results/figures/)
  exp3_sweep.png             하나씩 바꾸기: 윗줄 Rastrigin 성공 수, 아랫줄 성공까지 평균 라운드
  exp3_heatmap_c1c2.png      c1 × c2 (ω 0.5), Rastrigin 성공 수
  exp3_heatmap_w_c.png       ω × c (c1 = c2), 함수별 성공 수
  exp3_heatmap_c1c2_wide.png c1 × c2 넓힌 격자 (추가 실험용), 함수별 성공 수
  exp3_particles.png         입자 수: 기본값 vs 최종 조합
  summary_methods.png        마지막 답: 네 방법의 성공 수와 평균 라운드

- 모두 seed 0~99. 평균 라운드는 성공한 run만의 평균이다.
- 그림의 숫자는 전부 저장된 결과에서 읽는다. 입자 수 그림 아래의 seed 300개 재확인 숫자만 직접 적었다
  (exp3_recheck, exp3_recheck2, exp3_particles, exp3_particles_recheck 결과).

실행: python plot_exp3.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from exp_hyper import C1_WIDE, C2_WIDE, C_VALUES, EXP_NAME, SWEEPS, W_VALUES_B, cond_name
from exp_runner import load_history, load_runs
from plot_results import (AXIS, C_LDIW, C_W04, C_W05, C_W09, FUNC_TITLES, FUNCS, GRID, INK, INK2,
                          _save, _style)
from pso_core import first_hit_iter

C_FINAL = "#6a4ce2"           # 최종 조합 (기본값 ω 0.5는 다른 그림과 같은 초록)
FUNC_STYLE = {"sphere": (C_LDIW, "-", "o"), "rastrigin": (C_W04, "-", "s"), "ackley": (INK2, "--", "^")}
HEAT = LinearSegmentedColormap.from_list("heat", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DEFAULT = (0.5, 1.5, 1.5)
FINAL = (0.3, 3.0, 1.0)


def table_from_csv(exp_name):
    """{(조건, 함수): (성공 수, 성공까지 평균 라운드)}"""
    hits, total = {}, {}
    for r in load_runs(exp_name):
        key = (r["condition"], r["func"])
        total[key] = total.get(key, 0) + 1
        hits.setdefault(key, [])
        if r["hit_iter"] != "":
            hits[key].append(int(r["hit_iter"]))
    assert all(n == 100 for n in total.values()), "seed 100개가 아닌 조건이 있음"
    return {k: (len(h), np.mean(h) if h else np.nan) for k, h in hits.items()}


def stats_from_history(exp_name, name, func, T):
    """T라운드까지만 봤을 때 (성공 수, 성공까지 평균 라운드)"""
    hits = [first_hit_iter(row) for row in load_history(exp_name, name, func)[:, :T + 1]]
    ok = [h for h in hits if h is not None]
    return len(ok), np.mean(ok) if ok else np.nan


# ---------------------------------------------------------------------

def plot_sweep(tab):
    titles = {"w": "ω  (c1 = c2 = 1.5)", "c1": "c1  (ω = 0.5, c2 = 1.5)", "c2": "c2  (ω = 0.5, c1 = 1.5)"}
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.6), sharey="row")
    for j, key in enumerate(("w", "c1", "c2")):
        xs = SWEEPS[key]
        names = [cond_name(**dict(zip(("w", "c1", "c2"), DEFAULT), **{key: v})) for v in xs]
        ax = axes[0, j]
        ys = [tab[n, "rastrigin"][0] for n in names]
        color, ls, mk = FUNC_STYLE["rastrigin"]
        ax.plot(xs, ys, color=color, linestyle=ls, marker=mk, markersize=7, linewidth=2, clip_on=False)
        for x, y in zip(xs, ys):
            ax.annotate(str(y), (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
        ax.set_ylim(40, 108)
        ax.set_yticks([40, 60, 80, 100])
        ax.set_title(titles[key], fontsize=12)
        _style(ax)
        ax = axes[1, j]
        for func in FUNCS:
            color, ls, mk = FUNC_STYLE[func]
            ax.plot(xs, [tab[n, func][1] for n in names], color=color, linestyle=ls, marker=mk,
                    markersize=6, linewidth=2, label=FUNC_TITLES[func])
        ax.set_yscale("log")
        ax.set_yticks([5, 10, 30, 100, 300], ["5", "10", "30", "100", "300"])
        ax.minorticks_off()
        ax.set_xlabel({"w": "ω"}.get(key, key))
        _style(ax)
        for a in axes[:, j]:
            a.set_xticks(xs)
    axes[0, 0].set_ylabel("Rastrigin: successes / 100")
    axes[1, 0].set_ylabel("Mean iterations to success (log)")
    axes[1, 1].legend(loc="upper center", ncol=3, fontsize=9)
    fig.text(0.5, 0.0, "Sphere and Ackley: 100/100 in every setting. Mean iterations use successful runs only.",
             ha="center", color=INK2, fontsize=9)
    fig.subplots_adjust(hspace=0.16, wspace=0.08)
    _save(fig, "exp3_sweep.png")


def draw_heat(ax, M, xs, ys, xlabel, ylabel, title, boxes=()):
    """M[i][j] = ys[i], xs[j] 칸의 성공 수. boxes = [(x값, y값), ...] 테두리로 표시."""
    ax.pcolormesh(np.arange(len(xs) + 1), np.arange(len(ys) + 1), M, cmap=HEAT, vmin=0, vmax=100,
                  edgecolors="white", linewidth=2)
    for i in range(len(ys)):
        for j in range(len(xs)):
            ax.text(j + 0.5, i + 0.5, str(M[i][j]), ha="center", va="center", fontsize=10,
                    color="white" if M[i][j] >= 55 else INK)
    for bx, by in boxes:
        ax.add_patch(Rectangle((xs.index(bx) + 0.05, ys.index(by) + 0.05), 0.9, 0.9, fill=False,
                               edgecolor="#f2a600", linewidth=2.5))
    ax.set_xticks(np.arange(len(xs)) + 0.5, [f"{v:.1f}" for v in xs])
    ax.set_yticks(np.arange(len(ys)) + 0.5, [f"{v:.1f}" for v in ys])
    ax.invert_yaxis()              # 표처럼 작은 값이 위로 오게 (내말정리의 '왼쪽 위 / 오른쪽 아래'와 같은 방향)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12)


def plot_heat_c1c2(tab):
    M = [[tab[cond_name(0.5, c1, c2), "rastrigin"][0] for c1 in C_VALUES] for c2 in C_VALUES]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    draw_heat(ax, M, C_VALUES, C_VALUES, "c1", "c2", "Rastrigin: successes / 100  (ω = 0.5)", [(1.5, 1.5)])
    fig.text(0.5, -0.02, "Outlined cell = default. Sphere and Ackley: 100/100 in every cell.",
             ha="center", color=INK2, fontsize=9)
    _save(fig, "exp3_heatmap_c1c2.png")


def plot_heat_three(tab, xs, ys, to_wcc, xlabel, ylabel, box, note, width, fname):
    fig, axes = plt.subplots(1, 3, figsize=(width, 4.2))
    for k, (ax, func) in enumerate(zip(axes, FUNCS)):
        M = [[tab[cond_name(*to_wcc(x, y)), func][0] for x in xs] for y in ys]
        draw_heat(ax, M, xs, ys, xlabel, ylabel if k == 0 else "", FUNC_TITLES[func], [box])
    fig.text(0.5, -0.03, note, ha="center", color=INK2, fontsize=9)
    _save(fig, fname)


def plot_particles():
    from exp_particles import EXP_NAME as EXP_P, N_LIST, SAME_ROUNDS
    from exp_particles import cond_name as p_name
    series = [("Default (ω 0.5, c1 1.5, c2 1.5)", DEFAULT, C_W05, "--", "s", (14, -12)),
              ("Final (ω 0.3, c1 3.0, c2 1.0)", FINAL, C_FINAL, "-", "o", (-12, 8))]
    xs = np.arange(len(N_LIST))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for label, combo, color, ls, mk, offset in series:
        S = {f: [stats_from_history(EXP_P, p_name(*combo, n), f, SAME_ROUNDS) for n in N_LIST] for f in FUNCS}
        axes[0].plot(xs, [s[0] for s in S["rastrigin"]], color=color, linestyle=ls, marker=mk,
                     markersize=8, linewidth=2, label=label)
        for i, s in enumerate(S["rastrigin"]):
            if s[0] < 100:
                axes[0].annotate(str(s[0]), (xs[i], s[0]), xytext=offset, textcoords="offset points",
                                 ha="center", fontsize=9, color=INK)
        ok = np.array([all(S[f][i][0] == 100 for f in FUNCS) for i in range(len(N_LIST))])
        mean = np.array([np.mean([S[f][i][1] for f in FUNCS]) for i in range(len(N_LIST))])
        axes[1].plot(xs[ok], mean[ok], color=color, linestyle=ls, marker=mk, markersize=8, linewidth=2, label=label)
    axes[0].set_ylim(0, 106)
    axes[0].set_title("Rastrigin: successes / 100", fontsize=12)
    axes[1].set_ylim(0, 32)
    axes[1].set_title("Mean iterations to success (3 functions)", fontsize=12)
    for ax in axes:
        ax.set_xticks(xs, [str(n) for n in N_LIST])
        ax.set_xlim(-0.7, len(xs) - 0.6)
        ax.set_xlabel("Number of particles")
        _style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05))
    fig.text(0.5, -0.09, "Seed 0–99, 2000 iterations. Right panel: only settings with 100/100 on all three functions.\n"
             "Re-check with 300 seeds: Final at 20 particles 297/300, Final at 30 and Default at 50 particles 300/300 (Rastrigin).",
             ha="center", color=INK2, fontsize=9)
    _save(fig, "exp3_particles.png")


def plot_summary():
    rows = [("Default (ω 0.5)", EXP_NAME, cond_name(*DEFAULT), C_W05),
            ("Fixed ω 0.9", EXP_NAME, cond_name(0.9, 1.5, 1.5), C_W09),
            ("LDIW 0.9→0.4\n(Iter_max = 200)", "exp2_ldiw", "ldiw_r200", C_LDIW),
            ("Final (ω 0.3,\nc1 3.0, c2 1.0)", EXP_NAME, cond_name(*FINAL), C_FINAL)]
    succ, rounds = [], []
    for _, exp, name, _ in rows:
        T = load_history(exp, name, "sphere").shape[1] - 1
        s = {f: stats_from_history(exp, name, f, T) for f in FUNCS}
        assert s["sphere"][0] == s["ackley"][0] == 100
        succ.append(s["rastrigin"][0])
        rounds.append(np.mean([s[f][1] for f in FUNCS]))
    print("  네 방법:", [(r[0].replace("\n", " "), a, round(b, 1)) for r, a, b in zip(rows, succ, rounds)])
    y = np.arange(len(rows))[::-1]
    colors = [r[3] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.5), sharey=True)
    for ax, vals, fmt, title in [(axes[0], succ, "{:d}", "Rastrigin: successes / 100  (higher is better)"),
                                 (axes[1], rounds, "{:.1f}", "Mean iterations to success  (lower is better)")]:
        ax.barh(y, vals, height=0.5, color=colors)
        for yi, v in zip(y, vals):
            ax.annotate(fmt.format(v), (v, yi), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=11, color=INK)
        ax.set_xlim(0, max(vals) * 1.14)
        ax.set_title(title, fontsize=12, loc="left")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_color(AXIS)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=11, color=INK)
    fig.subplots_adjust(wspace=0.08)
    fig.text(0.5, -0.07, "Seed 0–99, 30 particles. Sphere and Ackley: 100/100 for all four. "
             "Iterations = mean over the three functions, successful runs only.",
             ha="center", color=INK2, fontsize=9)
    _save(fig, "summary_methods.png")


if __name__ == "__main__":
    print("그래프 그리는 중...")
    tab = table_from_csv(EXP_NAME)
    plot_sweep(tab)
    plot_heat_c1c2(tab)
    plot_heat_three(tab, W_VALUES_B, C_VALUES, lambda x, y: (x, y, y), "ω", "c  (c1 = c2)", (0.5, 1.5),
                    "Numbers = successes / 100. Outlined cell = default.", 13, "exp3_heatmap_w_c.png")
    plot_heat_three(tab, C1_WIDE, [c for c in C2_WIDE if c > 0], lambda x, y: (0.5, x, y), "c1", "c2", (1.5, 1.5),
                    "ω = 0.5. Numbers = successes / 100. Outlined cell = default.", 17, "exp3_heatmap_c1c2_wide.png")
    plot_particles()
    plot_summary()
