"""
실험 3 C단계 (3): 입자 수 추가 실험 두 가지

(나) recheck: "파라미터가 좋으면 입자를 덜 써도 되나?"를 다른 seed로 재확인
     - 최종 조합(ω 0.3, c1 3.0, c2 1.0) 입자 20개  vs  기본값(ω 0.5, c1 = c2 = 1.5) 입자 50개
     - seed 100~299 (seed 0~99는 exp3_particles 결과를 2000라운드에서 끊어 읽음)
     - 결과: results/exp3_particles_recheck/

(다) small: "입자가 적을 때 잘 찾은 건 ω 때문인가, c1 < c2 때문인가?"
     - ω 0.1 / 0.3 / 0.5  ×  (c1, c2) = (2.0, 2.5) / (2.5, 2.0)  = 조합 6개, 입자 5 / 10개
     - 두 순서 모두 c1 + c2 = 4.5라서 전체 힘은 같고 c1·c2의 순서만 다름
     - seed 0~99, 입자 30개는 exp3_hyper 결과를 그대로 읽어 옆에 보여줌
     - 결과: results/exp3_particles_small/

공통: 2000라운드, 함수 3개, 나머지는 실험 3과 같음 (clip_v0, 속도 상한 없음)

실행: python exp_particles2.py            (둘 다)
      python exp_particles2.py recheck    ((나)만)
      python exp_particles2.py small      ((다)만)
"""
import sys

import numpy as np

from exp_runner import load_history, run_experiment
from pso_core import DEFAULT_PARAMS, FUNCTIONS, SUCCESS_THRESHOLD, first_hit_iter

FUNCS = list(FUNCTIONS)
N_ROUNDS = 2000

# (나)
EXP_FIRST = "exp3_particles"            # seed 0~99
EXP_RECHECK = "exp3_particles_recheck"  # seed 100~299
RECHECK = [
    ("최종 조합", 0.3, 3.0, 1.0, 20),
    ("기본값", 0.5, 1.5, 1.5, 50),
]

# (다)
EXP_HYPER = "exp3_hyper"                # 입자 30개, seed 0~99
EXP_SMALL = "exp3_particles_small"
SMALL_W = [0.1, 0.3, 0.5]
SMALL_C = [(2.0, 2.5), (2.5, 2.0)]
SMALL_N = [5, 10]


def combo_name(w, c1, c2):
    return f"w{w:.1f}_c1-{c1:.1f}_c2-{c2:.1f}"


def make_params(w, c1, c2, n):
    return dict(DEFAULT_PARAMS, w=w, c1=c1, c2=c2, n_particles=n, n_iter=N_ROUNDS)


def get_hits(exp_name, name):
    """함수별 성공 라운드 목록 (2000라운드까지, seed마다 하나, 실패는 None)."""
    return {func: [first_hit_iter(row) for row in load_history(exp_name, name, func)[:, :N_ROUNDS + 1]]
            for func in FUNCS}


def describe(hits):
    """(성공 수 'S/R/A', 세 함수 평균 라운드, 'O' 또는 'X')"""
    ok = {f: [h for h in hits[f] if h is not None] for f in FUNCS}
    succ = "/".join(str(len(ok[f])) for f in FUNCS)
    mean = np.mean([np.mean(ok[f]) if ok[f] else np.nan for f in FUNCS])
    all_ok = all(len(ok[f]) == len(hits[f]) for f in FUNCS)
    return succ, mean, "O" if all_ok else "X"


def run_recheck():
    conds = {f"{combo_name(w, c1, c2)}_n{n}": make_params(w, c1, c2, n)
             for _, w, c1, c2, n in RECHECK}
    run_experiment(EXP_RECHECK, conds, funcs=FUNCS, seeds=range(100, 300))

    print(f"\n=== (나) 다른 seed로 재확인 ({N_ROUNDS}라운드, 성공 기준 f < {SUCCESS_THRESHOLD}) ===")
    print("  성공 수 = Sphere/Rastrigin/Ackley, 평균 = 세 함수의 성공까지 평균 라운드 (성공한 run만)")
    for label, w, c1, c2, n in RECHECK:
        name = f"{combo_name(w, c1, c2)}_n{n}"
        first = get_hits(EXP_FIRST, name)
        new = get_hits(EXP_RECHECK, name)
        groups = [
            ("seed 0~99", first),
            ("seed 100~199", {f: new[f][:100] for f in FUNCS}),
            ("seed 200~299", {f: new[f][100:] for f in FUNCS}),
            ("합계 (300개)", {f: first[f] + new[f] for f in FUNCS}),
        ]
        print(f"\n[{label}: ω {w}, c1 {c1}, c2 {c2}, 입자 {n}개]")
        for g_label, hits in groups:
            succ, mean, ox = describe(hits)
            print(f"  {g_label:14s} {succ:>13s}  평균 {mean:>6.1f}라운드  {ox}")


def run_small():
    conds = {f"{combo_name(w, c1, c2)}_n{n}": make_params(w, c1, c2, n)
             for n in SMALL_N for w in SMALL_W for c1, c2 in SMALL_C}
    run_experiment(EXP_SMALL, conds, funcs=FUNCS, seeds=range(100))

    print(f"\n=== (다) 입자가 적을 때: ω 때문인가, c1·c2 순서 때문인가 "
          f"({N_ROUNDS}라운드, 성공 기준 f < {SUCCESS_THRESHOLD}) ===")
    print("  성공 수 = Sphere/Rastrigin/Ackley (/100), 평균 = 세 함수의 성공까지 평균 라운드 (성공한 run만)")
    for n in SMALL_N + [30]:
        note = " (exp3_hyper 결과)" if n == 30 else ""
        print(f"\n[입자 {n}개]{note}")
        for w in SMALL_W:
            for c1, c2 in SMALL_C:
                name = combo_name(w, c1, c2)
                hits = get_hits(EXP_HYPER, name) if n == 30 else get_hits(EXP_SMALL, f"{name}_n{n}")
                succ, mean, ox = describe(hits)
                order = "c1 < c2" if c1 < c2 else "c1 > c2"
                print(f"  ω {w}, c1 {c1}, c2 {c2} ({order})  {succ:>13s}  평균 {mean:>6.1f}라운드  {ox}")


if __name__ == "__main__":
    modes = sys.argv[1:] or ["recheck", "small"]
    unknown = set(modes) - {"recheck", "small"}
    if unknown:
        sys.exit(f"알 수 없는 옵션: {', '.join(sorted(unknown))} (recheck 또는 small)")
    if "recheck" in modes:
        run_recheck()
    if "small" in modes:
        run_small()
