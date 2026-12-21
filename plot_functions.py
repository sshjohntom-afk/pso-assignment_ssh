"""
함수 소개 그림: Sphere / Rastrigin / Ackley가 어떻게 생겼는지 보여준다.
윗줄 = 3D 모양 (높이 = f 값), 아랫줄 = y = 0에서 자른 단면
(실험 결과를 쓰지 않고 pso_core.py의 함수 식만 그린다)

실행: python plot_functions.py
저장: results/figures/functions_shape.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_results import FUNC_TITLES, FUNCS, INK, INK2, _save, _style
from pso_core import FUNCTIONS

C_LINE, C_TRUE, C_FAKE = "#2370cd", "#00b894", "#f47230"


def local_minima(x, f):
    """단면에서 양옆보다 낮은 점의 위치 번호 (양 끝 제외)."""
    return [i for i in range(1, len(x) - 1) if f[i] < f[i - 1] and f[i] < f[i + 1]]


def main():
    fig = plt.figure(figsize=(12, 6.6))
    for k, name in enumerate(FUNCS):
        f = FUNCTIONS[name]["f"]
        lb, ub = FUNCTIONS[name]["bounds"]

        g = np.linspace(lb, ub, 201)
        XX, YY = np.meshgrid(g, g)
        Z = f(np.column_stack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
        ax = fig.add_subplot(2, 3, k + 1, projection="3d")
        ax.plot_surface(XX, YY, Z, cmap="Blues_r", rcount=100, ccount=100, linewidth=0, antialiased=True)
        ax.set_title(FUNC_TITLES[name], fontsize=14, color=INK, pad=2)
        ax.set_xlabel("x", labelpad=-6)
        ax.set_ylabel("y", labelpad=-6)
        ax.tick_params(labelsize=7, pad=-2)
        ax.view_init(elev=32, azim=-55)

        x = np.linspace(lb, ub, 2001)
        y = f(np.column_stack([x, np.zeros_like(x)]))
        ax = fig.add_subplot(2, 3, k + 4)
        ax.plot(x, y, color=C_LINE, linewidth=2)
        fake = [i for i in local_minima(x, y) if abs(x[i]) > 0.1]
        if fake:
            ax.plot(x[fake], y[fake], "v", color=C_FAKE, markersize=8, label="local minimum")
        ax.plot(0, 0, "o", color=C_TRUE, markersize=10, label="global minimum (0, 0)", clip_on=False, zorder=5)
        top = y.max()
        ax.set_ylim(-0.03 * top, top * 1.38)
        ax.set_xlabel("x  (slice at y = 0)")
        if k == 0:
            ax.set_ylabel("f")
        ax.legend(loc="upper center", ncol=1, fontsize=9, labelcolor=INK2)
        _style(ax)
    fig.subplots_adjust(hspace=0.18, wspace=0.18)
    _save(fig, "functions_shape.png")


if __name__ == "__main__":
    main()
