"""
확인용 (리포트용 아님): 입자들이 실제로 어떻게 움직이는지 스냅샷으로 보기

- 함수: Sphere, seed 0
- 조건 3개 (c1 = c2 = c): 약함 ω 0.1·c 0.5 / 기본 ω 0.5·c 1.5 / 셈 ω 0.9·c 2.5
- 0, 10, 50, 200라운드에서 입자 30개 위치를 등고선 위에 점으로 찍는다
- 고정 ω라 2000라운드 실험의 앞 200라운드와 같은 움직임이다
- 맨 오른쪽 칸은 마지막 라운드를 정답 (0, 0) 주변으로 확대한 것 (축 눈금으로 크기 확인)

실행: python peek_particles.py        → seed 0
      python peek_particles.py 61     → seed 61 (약함 조건에서 Sphere가 실패한 seed: 61, 81)
결과: results/figures/peek_particles_sphere_seed<번호>.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from pso_core import DEFAULT_PARAMS, FUNCTIONS, run_pso

FUNC = "sphere"
ROUNDS = [0, 10, 50, 200]
CONDS = [
    ("weak   (w=0.1, c=0.5)", 0.1, 0.5),
    ("default (w=0.5, c=1.5)", 0.5, 1.5),
    ("strong (w=0.9, c=2.5)", 0.9, 2.5),
]


def main(seed):
    f = FUNCTIONS[FUNC]["f"]
    lb, ub = FUNCTIONS[FUNC]["bounds"]
    out = os.path.join("results", "figures", f"peek_particles_{FUNC}_seed{seed}.png")

    g = np.linspace(lb, ub, 200)
    gx, gy = np.meshgrid(g, g)
    gz = f(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)

    n_col = len(ROUNDS) + 1
    fig, axes = plt.subplots(len(CONDS), n_col, figsize=(3.2 * n_col, 3.3 * len(CONDS)))
    for i, (label, w, c) in enumerate(CONDS):
        params = dict(DEFAULT_PARAMS, w=w, c1=c, c2=c, n_iter=max(ROUNDS))
        r = run_pso(FUNC, params=params, seed=seed, record_positions=True)
        P, H = r["positions"], r["history"]
        for j, t in enumerate(ROUNDS):
            ax = axes[i, j]
            ax.contour(gx, gy, gz, levels=12, colors="#bbbbbb", linewidths=0.6)
            ax.scatter(P[t, :, 0], P[t, :, 1], s=12, color="#2a6fdb", zorder=3)
            ax.plot(0, 0, marker="x", color="#d1495b", markersize=8, zorder=4)
            spread = np.mean(np.std(P[t], axis=0))
            ax.set_title(f"round {t}\nbest f = {H[t]:.1e}, spread = {spread:.1e}", fontsize=8)
            ax.set_xlim(lb, ub)
            ax.set_ylim(lb, ub)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(label, fontsize=9)

        # 확대 칸: 마지막 라운드, 정답 주변. 입자 대부분(중앙값 거리)과 best 위치가 보이게 범위를 정함
        t = ROUNDS[-1]
        ax = axes[i, -1]
        dist = np.linalg.norm(P[t], axis=1)
        half = 1.5 * max(np.linalg.norm(r["best_x"]), np.median(dist), 1e-12)
        half = min(half, ub)
        ax.scatter(P[t, :, 0], P[t, :, 1], s=12, color="#2a6fdb", zorder=3)
        ax.plot(0, 0, marker="x", color="#d1495b", markersize=8, zorder=4)
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_title(f"round {t}, zoom (±{half:.1e})\ndistance of best from (0,0) = {np.linalg.norm(r['best_x']):.1e}",
                     fontsize=8)

    fig.suptitle(f"{FUNC}, seed {seed}: particle positions (x = global minimum)", fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"저장: {out}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
