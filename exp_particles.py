"""
실험 3 C단계 (2): 입자 수 비교

- 입자 수: 5 / 10 / 20 / 30 / 50 / 100 / 200 / 500
  (1개는 제외: 입자가 하나면 pbest = gbest이고 처음 속도가 0이라 전혀 움직이지 않음)
- 조합 4개 (2026-12-21 승혁 결정)
  - 최종 조합       ω 0.3, c1 3.0, c2 1.0
  - 기존 1등        ω 0.3, c1 2.5, c2 1.0  (궁금해서, PPT에는 결과 보고 결정)
  - 기본값          ω 0.5, c1 1.5, c2 1.5
  - c1 < c2 대표    ω 0.1, c1 2.0, c2 2.5
- 두 가지 기준으로 비교 (한 번 돌리고 두 시점에서 끊어 읽음, 고정 ω라 가능)
  ① 같은 라운드 수: 2000라운드 시점
  ② 같은 계산 횟수: 함수 계산 60,000번 (= 기본 30개 × 2000라운드) 시점 → 라운드 = 60000 / 입자 수
     입자 5 → 12000라운드, 10 → 6000, 20 → 3000, 30 → 2000, 50 → 1200, 100 → 600, 200 → 300, 500 → 120
  그래서 실제로는 max(2000, 60000 / 입자 수) 라운드까지 돌린다
- 계산 횟수는 초기화(입자 수만큼 1번) 뺀 "라운드 × 입자 수"로 센다 (모든 입자 수에 똑같이 적용)
- 함수 3개 × seed 0~99, 나머지는 실험 3과 같음 (clip_v0, 속도 상한 없음)
- 결과: results/exp3_particles/

실행: python exp_particles.py
"""
import numpy as np

from exp_runner import load_history, run_experiment
from pso_core import DEFAULT_PARAMS, FUNCTIONS, SUCCESS_THRESHOLD, first_hit_iter

EXP_NAME = "exp3_particles"
FUNCS = list(FUNCTIONS)
SEEDS = range(100)

N_LIST = [5, 10, 20, 30, 50, 100, 200, 500]
SAME_ROUNDS = 2000
SAME_EVALS = 60000          # 30개 × 2000라운드

COMBOS = [
    ("최종 조합", 0.3, 3.0, 1.0),
    ("기존 1등", 0.3, 2.5, 1.0),
    ("기본값", 0.5, 1.5, 1.5),
    ("c1 < c2 대표", 0.1, 2.0, 2.5),
]


def rounds_for_evals(n):
    return SAME_EVALS // n


def cond_name(w, c1, c2, n):
    return f"w{w:.1f}_c1-{c1:.1f}_c2-{c2:.1f}_n{n}"


def make_conditions():
    conds = {}
    for _, w, c1, c2 in COMBOS:
        for n in N_LIST:
            n_iter = max(SAME_ROUNDS, rounds_for_evals(n))
            conds[cond_name(w, c1, c2, n)] = dict(DEFAULT_PARAMS, w=w, c1=c1, c2=c2,
                                                  n_particles=n, n_iter=n_iter)
    return conds


def stats_until(name, T):
    """T라운드까지만 봤을 때 함수별 (성공 수, 성공까지 평균 라운드)."""
    out = {}
    for func in FUNCS:
        H = load_history(EXP_NAME, name, func)[:, :T + 1]
        hits = [h for h in (first_hit_iter(row) for row in H) if h is not None]
        out[func] = (len(hits), H.shape[0], np.mean(hits) if hits else np.nan)
    return out


def summarize():
    print(f"\n=== 실험 3 C단계 (2): 입자 수 비교 (성공 기준 f < {SUCCESS_THRESHOLD}) ===")
    print("  성공 수 = Sphere/Rastrigin/Ackley (/100), O = 세 함수 모두 100/100")
    print(f"  ① 같은 라운드 수 ({SAME_ROUNDS}라운드): 평균 = 세 함수의 성공까지 평균 라운드")
    print(f"  ② 같은 계산 횟수 ({SAME_EVALS:,}번): 평균 = 세 함수의 성공까지 평균 계산 횟수 (라운드 × 입자 수)")
    for label, w, c1, c2 in COMBOS:
        print(f"\n[{label}: ω {w}, c1 {c1}, c2 {c2}]")
        print(f"  {'입자 수':>6s} | {'① 성공 수':>13s} {'평균 라운드':>10s} {'O/X':>4s} | "
              f"{'② 라운드':>8s} {'성공 수':>13s} {'평균 계산 횟수':>13s} {'O/X':>4s}")
        for n in N_LIST:
            name = cond_name(w, c1, c2, n)
            cells = []
            for T, unit in [(SAME_ROUNDS, 1), (rounds_for_evals(n), n)]:
                s = stats_until(name, T)
                succ = "/".join(str(s[f][0]) for f in FUNCS)
                ok = all(s[f][0] == s[f][1] for f in FUNCS)
                m = np.mean([s[f][2] for f in FUNCS]) * unit
                cells.append((T, succ, m, "O" if ok else "X"))
            (_, s1, m1, o1), (t2, s2, m2, o2) = cells
            print(f"  {n:>6d} | {s1:>13s} {m1:>10.1f} {o1:>4s} | {t2:>8d} {s2:>13s} {m2:>13,.0f} {o2:>4s}")


if __name__ == "__main__":
    conds = make_conditions()
    print(f"조건 {len(conds)}개 (조합 {len(COMBOS)}개 × 입자 수 {len(N_LIST)}개) × 함수 {len(FUNCS)}개 × seed 100")
    run_experiment(EXP_NAME, conds, funcs=FUNCS, seeds=SEEDS)
    summarize()
