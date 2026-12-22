"""
부록: 입자 30개가 모두 바닥에 모이는 모습 (Rastrigin, 같은 seed, ω 0.9 고정 vs LDIW)

- 같은 seed라서 처음 위치가 두 쪽 모두 똑같다. ω만 다르다.
- 두 쪽 모두 200라운드 안에 "하나라도 도달"은 하지만, "30개 모두 도달"은 LDIW만 한다
- 라운드 사이는 직선으로 이어 그린다 (그림용, 계산과는 무관)

실행: python animate_all.py
저장: results/figures/pso_animation_all.gif
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from animate import C_GBEST, C_PARTICLE, C_TRUE, FIG_DIR, FUNC, INK, draw_background
from pso_core import DEFAULT_PARAMS, FUNCTIONS, SUCCESS_THRESHOLD, run_pso

SEED, ROUNDS, SUB, FPS = 32, 200, 2, 20
RUNS = [("ω 0.9 고정", dict(w=0.9)), ("LDIW (ω 0.9 → 0.4)", dict(w_schedule="ldiw"))]


def main(out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.9), dpi=80)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.09, wspace=0.05)
    title = fig.text(0.5, 0.94, "", ha="center", va="center", fontsize=24, color=INK)
    parts = []
    for ax, (name, p) in zip(axes, RUNS):
        P = run_pso(FUNC, dict(DEFAULT_PARAMS, n_iter=ROUNDS, **p), seed=SEED, record_positions=True)["positions"]
        F = FUNCTIONS[FUNC]["f"](P.reshape(-1, 2)).reshape(P.shape[:2])
        n = (F < SUCCESS_THRESHOLD).sum(axis=1)
        print(name, "하나라도", int(np.argmax(n > 0)) if n.any() else None,
              "모두", int(np.argmax(n == 30)) if (n == 30).any() else None, "끝", int(n[-1]))
        draw_background(ax)
        dots = ax.scatter(P[0][:, 0], P[0][:, 1], s=60, color=C_PARTICLE, edgecolors="white", linewidths=0.8, zorder=4)
        ax.set_title(name, fontsize=20, color=INK, pad=8)
        label = ax.text(0.5, -0.05, "", transform=ax.transAxes, ha="center", va="center", fontsize=19, color=INK)
        parts.append((P, n, dots, label))
    frames = [(t, k / SUB) for t in range(ROUNDS) for k in range(SUB)] + [(ROUNDS, 0.0)]
    images = []
    for t, a in frames:
        title.set_text(f"라운드 {t}")
        for P, n, dots, label in parts:
            dots.set_offsets(P[t] if a == 0 else (1 - a) * P[t] + a * P[t + 1])
            done = n[t] == 30
            label.set_text("30개 모두 바닥에 도달" if done else f"바닥에 있는 입자 {n[t]} / 30개")
            label.set_color("#008a6e" if done else INK)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    sample = images[0].copy()
    for k, c in enumerate(("#008a6e", C_TRUE, C_PARTICLE, "white", "white")):
        sample.paste(c, (0, 40 * k, 300, 40 * k + 40))
    palette = sample.quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    q[0].save(out, save_all=True, append_images=q[1:], duration=[1000 // FPS] * (len(q) - 1) + [3000], loop=0)
    print(out, f"{os.path.getsize(out) / 1e6:.1f} MB")
    return images


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(FIG_DIR, "pso_animation_all.gif"))
