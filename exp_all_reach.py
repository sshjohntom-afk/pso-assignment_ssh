"""
궁금해서 해 보는 실험: 입자 30개가 모두 진짜 바닥에 도달하는 건 언제일까?

- 지금까지의 성공: 30개 중 하나라도 f < 1e-4 (gbest 기준)
- 이번에 보는 것: 같은 라운드에 30개의 "현재 위치"가 모두 f < 1e-4
- 조건 5개: 기본값 / ω 0.9 / LDIW (Iter_max = 200) / LDIW (Iter_max = 2000) / 최종 조합
  (LDIW는 Iter_max만큼만 돌고, 나머지는 2000라운드)
- 함수 3개 × seed 0~99, 나머지는 기본 설정

실행: python exp_all_reach.py
저장: results/exp4_all_reach/runs.csv (다시 실행하면 처음부터 새로 쓴다)
"""
import csv
import os
import time

import numpy as np

from pso_core import DEFAULT_PARAMS, FUNCTIONS, SUCCESS_THRESHOLD, first_hit_iter, run_pso

CONDITIONS = {
    "기본값 (w0.5)":          dict(DEFAULT_PARAMS, n_iter=2000),
    "w0.9":                   dict(DEFAULT_PARAMS, n_iter=2000, w=0.9),
    "LDIW (Iter_max=200)":    dict(DEFAULT_PARAMS, n_iter=200, w_schedule="ldiw"),
    "LDIW (Iter_max=2000)":   dict(DEFAULT_PARAMS, n_iter=2000, w_schedule="ldiw"),
    "최종 (w0.3 c1 3 c2 1)":  dict(DEFAULT_PARAMS, n_iter=2000, w=0.3, c1=3.0, c2=1.0),
}
SEEDS = range(100)
OUT = os.path.join("results", "exp4_all_reach", "runs.csv")


def measure(func, params, seed):
    """(첫 입자 도달 라운드, 30개 모두 도달 라운드, 마지막 라운드에 바닥에 있는 입자 수). 도달 못 하면 None."""
    r = run_pso(func, params=params, seed=seed, record_positions=True)
    P = r["positions"]                                    # (라운드+1, 입자 수, 2)
    F = FUNCTIONS[func]["f"](P.reshape(-1, 2)).reshape(P.shape[:2])
    inside = F < SUCCESS_THRESHOLD                        # 라운드마다, 입자마다 바닥에 있는지
    all_rounds = np.where(inside.all(axis=1))[0]
    first = first_hit_iter(r["history"])
    return (None if first is None else int(first),
            int(all_rounds[0]) if len(all_rounds) else None,
            int(inside[-1].sum()))


def mean_or_dash(values):
    return f"{np.mean(values):.1f}" if values else "-"


def main():
    start = time.perf_counter()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = []
    with open(OUT, "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["condition", "func", "seed", "first_round", "all_round", "inside_at_end"])
        for name, params in CONDITIONS.items():
            for func in FUNCTIONS:
                for seed in SEEDS:
                    first, all_, end = measure(func, params, seed)
                    rows.append((name, func, first, all_, end))
                    writer.writerow([name, func, seed,
                                     "" if first is None else first, "" if all_ is None else all_, end])
                fp.flush()
            print(f"  [완료] {name}")

    for func in FUNCTIONS:
        print(f"\n[{func}]")
        for name in CONDITIONS:
            sel = [r for r in rows if r[0] == name and r[1] == func]
            first = [r[2] for r in sel if r[2] is not None]
            all_ = [r[3] for r in sel if r[3] is not None]
            print(f"  {name}")
            print(f"    하나라도 도달: {len(first):3d}/{len(sel)}, 평균 {mean_or_dash(first)}라운드")
            print(f"    30개 모두 도달: {len(all_):3d}/{len(sel)}, 평균 {mean_or_dash(all_)}라운드")
            print(f"    마지막 라운드에 바닥에 있는 입자: 평균 {np.mean([r[4] for r in sel]):.1f}개")
    print("\n평균 라운드는 도달한 seed만의 평균")
    print(f"전체 실행 시간: {time.perf_counter() - start:.1f}s, 저장: {OUT}")


if __name__ == "__main__":
    main()
