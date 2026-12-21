"""
실험 3 C단계 (1): 1등 후보를 다른 seed로 다시 확인

- 후보: A + B단계 1등 규칙 상위 10개 + 기본값 (ω 0.5, c1 = c2 = 1.5)
  (seed 0~99 결과, 2026-12-20 20:49 기준 순위를 그대로 적어 둠)
- 새 seed 100~199로 다시 돌려서, seed 0~99 때 순위가 운이 아니었는지 본다
- 결과는 results/exp3_recheck/ 에 따로 저장 (seed 0~99 기록과 섞이지 않게)
- 나머지 설정은 실험 3과 같음 (고정 ω, 2000라운드, 입자 30, clip_v0, 속도 상한 없음)
- 1등 규칙도 같음: 세 함수 모두 100/100인 조합 중 세 함수 평균 라운드가 가장 적은 것

실행: python exp_hyper_c.py

C단계 (1-2): 최종 후보 두 개만 seed 200~299로 한 번 더 (2026-12-21 승혁 결정)
- ω 0.3, c1 2.5, c2 1.0 (seed 0~99 1등, seed 100~199에서 Rastrigin 98)
- ω 0.3, c1 3.0, c2 1.0 (seed 0~99 2등, seed 100~199 1등)
- 결과는 results/exp3_recheck2/ 에 따로 저장, seed 0~299 (300개) 합계도 출력

실행: python exp_hyper_c.py final
"""
import sys
from exp_runner import load_runs, run_experiment
from exp_hyper import FUNCS, cond_name, cond_stats, make_params

EXP_NAME = "exp3_recheck"
SEEDS_NEW = range(100, 200)

# (ω, c1, c2), seed 0~99 순위 순서
CANDIDATES = [
    (0.3, 2.5, 1.0),
    (0.3, 3.0, 1.0),
    (0.1, 2.5, 2.0),
    (0.3, 3.5, 1.0),
    (0.3, 3.0, 1.5),
    (0.1, 2.0, 2.5),
    (0.5, 2.5, 0.5),
    (0.3, 3.5, 0.5),
    (0.5, 2.5, 1.0),
    (0.3, 3.0, 0.5),
]
DEFAULT = (0.5, 1.5, 1.5)


def ranks(names, rows):
    """1등 규칙 순위: 세 함수 100/100인 것만 평균 라운드 순으로 1, 2, 3... 나머지는 '-'."""
    ok = []
    for n in names:
        _, all_100, m = cond_stats(rows, n)
        if all_100:
            ok.append((m, n))
    ok.sort()
    return {n: i for i, (_, n) in enumerate(ok, 1)}


def describe(rows, name):
    per_func, all_100, m = cond_stats(rows, name)
    succ = "/".join(str(per_func[f][0]) for f in FUNCS)
    return succ, all_100, m


EXP_NAME_FINAL = "exp3_recheck2"
SEEDS_FINAL = range(200, 300)
FINAL_TWO = [(0.3, 2.5, 1.0), (0.3, 3.0, 1.0)]


def run_final():
    conds = {cond_name(*c): make_params(*c) for c in FINAL_TWO}
    print(f"최종 후보 {len(FINAL_TWO)}개, 함수 {len(FUNCS)}개 × seed 200~299")
    run_experiment(EXP_NAME_FINAL, conds, funcs=FUNCS, seeds=SEEDS_FINAL)

    groups = [("seed 0~99", load_runs("exp3_hyper")),
              ("seed 100~199", load_runs(EXP_NAME)),
              ("seed 200~299", load_runs(EXP_NAME_FINAL))]
    names = list(conds)
    pooled = [r for _, rows in groups for r in rows if r["condition"] in names]

    print(f"\n=== 실험 3 C단계 (1-2): 최종 후보 두 개, seed 묶음별 + 300개 합계 ===")
    print("  성공 수 = Sphere/Rastrigin/Ackley, 평균 = 세 함수 평균 라운드 (성공한 run 기준), O = 세 함수 모두 전부 성공")
    for name in names:
        print(f"\n  [{name}]")
        for label, rows in groups + [("합계 seed 0~299", pooled)]:
            per_func, all_ok, m = cond_stats(rows, name)
            succ = "/".join(f"{per_func[f][0]}" for f in FUNCS)
            total = per_func[FUNCS[0]][1]
            print(f"    {label:16s} 성공 {succ:>13s} (각 /{total})   평균 {m:6.1f}   {'O' if all_ok else 'X'}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "final":
        run_final()
        sys.exit()

    combos = CANDIDATES + [DEFAULT]
    names = [cond_name(*c) for c in combos]
    conds = {cond_name(*c): make_params(*c) for c in combos}

    print(f"후보 {len(CANDIDATES)}개 + 기본값, 함수 {len(FUNCS)}개 × seed 100~199")
    run_experiment(EXP_NAME, conds, funcs=FUNCS, seeds=SEEDS_NEW)

    old_rows = load_runs("exp3_hyper")
    new_rows = load_runs(EXP_NAME)
    old_rank = ranks(names, old_rows)
    new_rank = ranks(names, new_rows)

    print(f"\n=== 실험 3 C단계 (1): 다른 seed로 다시 확인 ===")
    print("  성공 수 = Sphere/Rastrigin/Ackley, 평균 = 세 함수 평균 라운드, 순위 = 이 11개 안에서 1등 규칙 순위")
    print(f"\n  {'조합':22s} | {'seed 0~99':^32s} | {'seed 100~199':^32s}")
    print(f"  {'':22s} | {'성공 수':>13s} {'평균':>7s} {'순위':>5s} {'O/X':>4s} | {'성공 수':>13s} {'평균':>7s} {'순위':>5s} {'O/X':>4s}")
    for name in names:
        cells = []
        for rows, rk in [(old_rows, old_rank), (new_rows, new_rank)]:
            succ, all_100, m = describe(rows, name)
            cells.append(f"{succ:>13s} {m:>7.1f} {str(rk.get(name, '-')):>5s} {'O' if all_100 else 'X':>4s}")
        label = name + (" (기본값)" if name == cond_name(*DEFAULT) else "")
        print(f"  {label:22s} | {cells[0]} | {cells[1]}")
