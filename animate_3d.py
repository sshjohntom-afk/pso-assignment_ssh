"""
3D 버전: Rastrigin 가운데 부분을 확대해서, 입자가 웅덩이에 모이는 모습을 보여준다 (선택용)

- animate.py와 같은 실행(seed 62, 기본값 vs 최종 조합)을 3D로 그린 것
- 높이 = f 값. 가운데(-VIEW ~ VIEW)만 보여주고, 그 밖에 있는 입자는 그리지 않는다
- 입자는 곡면에 가려지지 않게 항상 위에 그린다

실행: python animate_3d.py
저장: results/figures/pso_animation_3d.gif
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from animate import C_GBEST, C_PARTICLE, C_TRUE, FIG_DIR, FPS, FUNC, INK, ROUNDS, SUB, run_all, status
from pso_core import FUNCTIONS

VIEW = 2.5
ELEV, AZIM_START, AZIM_END = 52, -76, -58     # 천천히 돌려서 깊이가 느껴지게 한다


def height(XY):
    return FUNCTIONS[FUNC]["f"](np.atleast_2d(XY))


def setup(ax):
    g = np.linspace(-VIEW, VIEW, 121)
    XX, YY = np.meshgrid(g, g)
    Z = height(np.column_stack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    ax.computed_zorder = False
    ax.plot_surface(XX, YY, Z, cmap="Blues", rcount=121, ccount=121, linewidth=0, antialiased=False,
                    zorder=1)
    ax.plot([0], [0], [0], "+", color=C_TRUE, markersize=26, markeredgewidth=4, zorder=2)
    ax.set_xlim(-VIEW, VIEW)
    ax.set_ylim(-VIEW, VIEW)
    ax.set_zlim(0, 55)
    ax.set_box_aspect((1, 1, 0.45), zoom=1.06)
    ax.set_axis_off()


def main(preview=False):
    runs = run_all()
    fig = plt.figure(figsize=(12, 6.9), dpi=90)
    title = fig.text(0.5, 0.94, "", ha="center", va="center", fontsize=24, color=INK)
    parts = []
    for k, run in enumerate(runs):
        ax = fig.add_axes([0.005 + 0.5 * k, 0.08, 0.49, 0.77], projection="3d")
        setup(ax)
        fig.text(0.25 + 0.5 * k, 0.865, run["label"], ha="center", va="center", fontsize=20, color=INK)
        dots, = ax.plot([], [], [], "o", color=C_PARTICLE, markersize=8, markeredgecolor="white",
                        markeredgewidth=0.8, zorder=3)
        star, = ax.plot([], [], [], "*", color=C_GBEST, markersize=22, markeredgecolor="white", zorder=4)
        label = fig.text(0.25 + 0.5 * k, 0.05, "", ha="center", va="center", fontsize=19, color=INK)
        parts.append((ax, run, dots, star, label))

    frames = [(t, k / SUB) for t in range(ROUNDS) for k in range(SUB)] + [(ROUNDS, 0.0)] * (3 * FPS)
    todo = [0, 30, 110, len(frames) - 1] if preview else range(len(frames))
    images = []
    for i in todo:
        t, a = frames[i]
        title.set_text(f"라운드 {t}")
        for ax, run, dots, star, label in parts:
            X = run["P"][t] if a == 0 else (1 - a) * run["P"][t] + a * run["P"][t + 1]
            X = X[np.all(np.abs(X) <= VIEW, axis=1)]
            dots.set_data_3d(X[:, 0], X[:, 1], height(X) if len(X) else [])
            G = run["G"][t]
            shown = np.all(np.abs(G) <= VIEW)
            star.set_data_3d([G[0]] if shown else [], [G[1]] if shown else [], height(G) if shown else [])
            label.set_text(status(run, t))
            ax.view_init(elev=ELEV, azim=AZIM_START + (AZIM_END - AZIM_START) * i / (len(frames) - 1))
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)

    if preview:
        W = Image.new("RGB", (images[0].width * 2, images[0].height * 2))
        for i, im in enumerate(images):
            W.paste(im, (i % 2 * im.width, i // 2 * im.height))
        W.save(sys.argv[2])
        return
    sample = images[0].copy()
    for k, c in enumerate((C_GBEST, C_TRUE, C_PARTICLE, "white", "white")):
        sample.paste(c, (0, 40 * k, 300, 40 * k + 40))
    palette = sample.quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    path = os.path.join(FIG_DIR, "pso_animation_3d.gif")
    images[0].save(path, save_all=True, append_images=images[1:], duration=round(1000 / FPS), loop=0)
    print(f"  저장: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(preview=len(sys.argv) > 2 and sys.argv[1] == "preview")
