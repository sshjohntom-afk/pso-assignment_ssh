"""
보너스: 등고선 위에서 입자가 움직이는 모습 (Rastrigin, 같은 seed, 기본값 vs 최종 조합)

- 같은 seed라서 처음 위치가 두 쪽 모두 똑같다. 파라미터만 다르다.
- seed 62: 기본값은 가짜 바닥에서 멈추고 최종 조합은 진짜 바닥을 찾는 예시
  (seed 0~99 중 기본값이 실패한 7개 가운데 하나. 최종 조합은 7개 모두 성공했다)
- 움직임이 부드럽게 보이도록 라운드 사이를 직선으로 이어 그린다 (그림용, 계산과는 무관)

실행: python animate.py            (GIF와 장면 그림 둘 다)
      python animate.py still      (장면 그림만)
저장: results/figures/pso_animation.gif, results/figures/pso_animation_still.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pso_core import DEFAULT_PARAMS, FUNCTIONS, SUCCESS_THRESHOLD, run_pso

FUNC, SEED = "rastrigin", 62
ROUNDS = 60                   # 화면에 보여줄 라운드 수
SUB = 3                       # 라운드 하나를 몇 장으로 나눠 그릴지
FPS = 15
FIG_DIR = os.path.join("results", "figures")
STILL_ROUNDS = [0, 10, 36, 60]

COMBOS = [("기본값", dict(w=0.5, c1=1.5, c2=1.5)),
          ("최종 조합", dict(w=0.3, c1=3.0, c2=1.0))]
C_PARTICLE, C_GBEST, C_TRUE, INK = "#191919", "#ec4647", "#00b894", "#191919"

# 한글 글꼴: 맥 → 리눅스 순서로 있는 것을 쓴다
_have = {f.name for f in fm.fontManager.ttflist}
_font = [n for n in ("Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP") if n in _have]
plt.rcParams.update({"font.family": _font[:1] + ["DejaVu Sans"], "axes.unicode_minus": False})


def run_all():
    out = []
    for label, p in COMBOS:
        r = run_pso(FUNC, dict(DEFAULT_PARAMS, n_iter=2000, **p), seed=SEED, record_positions=True)
        P = r["positions"][:ROUNDS + 1]
        f = FUNCTIONS[FUNC]["f"]
        # 라운드마다 무리 최고 위치: 지금까지 나온 위치 중 f가 가장 작은 곳
        best, best_f, G = None, np.inf, []
        for X in P:
            fx = f(X)
            i = int(np.argmin(fx))
            if fx[i] < best_f:
                best, best_f = X[i].copy(), fx[i]
            G.append(best)
        assert np.allclose([f(g[None])[0] for g in G], r["history"][:ROUNDS + 1])
        out.append(dict(label=label, P=P, G=np.array(G), F=r["history"][:ROUNDS + 1], final_f=r["best_f"]))
        print(f"  {label}: {ROUNDS}라운드 f = {r['history'][ROUNDS]:.6f}, 2000라운드 f = {r['best_f']:.6f}")
    return out


def draw_background(ax):
    lb, ub = FUNCTIONS[FUNC]["bounds"]
    g = np.linspace(lb, ub, 301)
    XX, YY = np.meshgrid(g, g)
    Z = FUNCTIONS[FUNC]["f"](np.column_stack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    ax.contourf(XX, YY, Z, levels=12, cmap="Blues", alpha=0.75)
    ax.contour(XX, YY, Z, levels=12, colors="white", linewidths=0.4)
    ax.plot(0, 0, "+", color=C_TRUE, markersize=26, markeredgewidth=4, zorder=3)
    ax.set_xlim(lb, ub)
    ax.set_ylim(lb, ub)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_swarm(ax, X, G, size):
    dots = ax.scatter(X[:, 0], X[:, 1], s=size, color=C_PARTICLE, edgecolors="white", linewidths=0.8, zorder=4)
    star, = ax.plot(*G, "*", color=C_GBEST, markersize=np.sqrt(size) * 2.6, markeredgecolor="white", zorder=5)
    return dots, star


def status(run, t):
    f = run["F"][t]
    if f < SUCCESS_THRESHOLD:
        return "진짜 바닥 도착"
    if t == ROUNDS and run["final_f"] >= SUCCESS_THRESHOLD:
        return f"가짜 바닥에서 멈춤 (높이 {f:.2f})"
    return f"무리 최고 높이 {f:.2f}"


def make_gif(runs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.9), dpi=90)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.09, wspace=0.05)
    title = fig.text(0.5, 0.94, "", ha="center", va="center", fontsize=24, color=INK)
    parts = []
    for ax, run in zip(axes, runs):
        draw_background(ax)
        dots, star = draw_swarm(ax, run["P"][0], run["G"][0], 60)
        ax.set_title(run["label"], fontsize=20, color=INK, pad=8)
        label = ax.text(0.5, -0.05, "", transform=ax.transAxes, ha="center", va="center", fontsize=19, color=INK)
        parts.append((run, dots, star, label))

    frames = [(t, k / SUB) for t in range(ROUNDS) for k in range(SUB)] + [(ROUNDS, 0.0)] * (3 * FPS)

    def update(frame):
        t, a = frame
        title.set_text(f"라운드 {t}")
        for run, dots, star, label in parts:
            X = run["P"][t] if a == 0 else (1 - a) * run["P"][t] + a * run["P"][t + 1]
            dots.set_offsets(X)
            star.set_data([run["G"][t][0]], [run["G"][t][1]])
            label.set_text(status(run, t))

    path = os.path.join(FIG_DIR, "pso_animation.gif")
    images = []
    for frame in frames:
        update(frame)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    # GIF는 색을 256개까지만 쓸 수 있다. 별·십자 색이 흐려지지 않게 그 색을 넣은 공통 색표를 만든다
    sample = images[0].copy()
    for k, c in enumerate((C_GBEST, C_TRUE, C_PARTICLE, "white", "white")):
        sample.paste(c, (0, 40 * k, 300, 40 * k + 40))
    palette = sample.quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / FPS), loop=0)
    print(f"  저장: {path} ({os.path.getsize(path) / 1e6:.1f} MB, {len(frames)}장)")


def make_still(runs):
    fig, axes = plt.subplots(2, len(STILL_ROUNDS), figsize=(16, 8.9), dpi=120)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.93, bottom=0.05, wspace=0.05, hspace=0.17)
    for i, run in enumerate(runs):
        for j, t in enumerate(STILL_ROUNDS):
            ax = axes[i, j]
            draw_background(ax)
            draw_swarm(ax, run["P"][t], run["G"][t], 45)
            if i == 0:
                ax.set_title(f"라운드 {t}", fontsize=22, color=INK, pad=8)
            ax.text(0.5, -0.065, status(run, t), transform=ax.transAxes, ha="center", va="center",
                    fontsize=17, color=INK)
        axes[i, 0].text(-0.05, 0.5, run["label"].replace(" ", "\n"), transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=22, color=INK)
    path = os.path.join(FIG_DIR, "pso_animation_still.png")
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"  저장: {path}")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    print(f"{FUNC}, seed {SEED}")
    runs = run_all()
    make_still(runs)
    if "still" not in sys.argv[1:]:
        make_gif(runs)
