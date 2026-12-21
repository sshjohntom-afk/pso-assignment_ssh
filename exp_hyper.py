"""
실험 3: 하이퍼파라미터 (ω, c1, c2)

A단계: 하나씩 바꾸기
- 기본값 ω = 0.5, c1 = c2 = 1.5에서 파라미터 하나만 바꾼다.
  - ω  : 0.1 ~ 0.9 (0.1 간격)
  - c1 : 0.5 / 1.0 / 1.5 / 2.0 / 2.5 (c2 = 1.5 고정)
  - c2 : 0.5 / 1.0 / 1.5 / 2.0 / 2.5 (c1 = 1.5 고정)

B단계: 두 개씩 같이 바꾸기 (경향만 볼 수 있게 5 × 5)
  - 격자 ① c1 × c2 : c1, c2 각각 0.5 / 1.0 / 1.5 / 2.0 / 2.5, ω = 0.5 고정
  - 격자 ② ω × c   : ω 0.1 / 0.3 / 0.5 / 0.7 / 0.9 × c (c1 = c2) 0.5 / 1.0 / 1.5 / 2.0 / 2.5
  - A단계와 겹치는 조합은 조건 이름이 같아서 다시 돌지 않는다

B단계 추가: c1 × c2 범위 넓히기 (1등이 c1 최대·c2 최소 모서리에 있어서, 2026-12-20 승혁 결정)
  - c1 0.5 ~ 4.0 (0.5 간격) × c2 0.0 ~ 2.5 (0.5 간격), ω = 0.5 고정
  - 기존 c1 × c2 격자 25칸은 이미 돌았으므로 새 23칸만 돈다
  - c2 = 0.0은 "무리 최고 위치(gbest)를 전혀 따르지 않는" 극단 비교용
    (실행해 보니 초기 속도 0 + 처음 pbest = X 때문에 입자가 전혀 움직이지 않음 → 비교에서 제외)

B단계 추가 2: 세 개 같이 바꾸기 5 × 5 × 5 (2026-12-20 승혁 결정, 1등 찾기 + "무엇과 엮였을 때 좋은가")
  - ω 0.1 / 0.3 / 0.5 / 0.7 / 0.9 × c1 0.5 ~ 2.5 × c2 0.5 ~ 2.5
  - ω마다 c1 × c2 5 × 5 표를 나란히 출력 (앞의 c1 × c2 격자와 같은 모양)
  - 이미 돈 45개(ω 0.5 전부, 다른 ω의 c1 = c2 칸)는 건너뜀

B단계 추가 3: ω 0.1·0.3에서 c1·c2 넓히기 (5 × 5 × 5의 1·2위가 c1 2.5 가장자리, 3위가 c2 2.5 가장자리라서)
  - ω 0.1 / 0.3 × c1 0.5 ~ 4.0 × c2 0.5 ~ 3.0 (0.5 간격)
  - 이미 돈 50개(5 × 5 × 5의 ω 0.1·0.3 부분)는 건너뜀

공통
- 고정 ω, 2000라운드 (실험 1·1-1 결론), 나머지는 기본 설정 (입자 30, clip_v0, 속도 상한 없음)
- 함수 3개 × seed 0~99
- 1등 규칙 (2026-12-20 승혁 결정): 2000라운드 안에 세 함수 모두 100/100인 조합 중
  "세 함수의 성공까지 평균 라운드"를 다시 평균한 값이 가장 작은 조합
- 같은 파라미터 조합은 조건 이름이 같아서 한 번만 돈다 (기본값 조합은 세 묶음이 공유)

실행: python exp_hyper.py
"""
import numpy as np

from exp_runner import load_runs, run_experiment
from pso_core import DEFAULT_PARAMS, FUNCTIONS, SUCCESS_THRESHOLD

EXP_NAME = "exp3_hyper"
FUNCS = list(FUNCTIONS)
N_ITER = 2000

BASE = dict(w=0.5, c1=1.5, c2=1.5)

# A단계: 하나씩 바꾸기 (값은 소수 오차가 없도록 직접 적음)
SWEEPS = {
    "w":  [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "c1": [0.5, 1.0, 1.5, 2.0, 2.5],
    "c2": [0.5, 1.0, 1.5, 2.0, 2.5],
}


def cond_name(w, c1, c2):
    """조건 이름: 예) w0.5_c1-1.5_c2-1.5"""
    return f"w{w:.1f}_c1-{c1:.1f}_c2-{c2:.1f}"


def make_params(w, c1, c2):
    return dict(DEFAULT_PARAMS, w=w, c1=c1, c2=c2, n_iter=N_ITER)


def sweep_conditions(key):
    """파라미터 하나(key)만 바꾼 조건들. 순서 = SWEEPS[key] 순서."""
    conds = {}
    for v in SWEEPS[key]:
        p = dict(BASE, **{key: v})
        conds[cond_name(**p)] = make_params(**p)
    return conds


def stage_a_conditions():
    conds = {}
    for key in SWEEPS:
        conds.update(sweep_conditions(key))   # 겹치는 기본값 조합은 한 번만 들어감
    return conds


# B단계: 두 개씩 같이 바꾸기 (5 × 5 격자 두 개)
C_VALUES = [0.5, 1.0, 1.5, 2.0, 2.5]
W_VALUES_B = [0.1, 0.3, 0.5, 0.7, 0.9]

# 격자마다 (가로 이름, 가로 값, 세로 이름, 세로 값, (가로, 세로) → (w, c1, c2))
GRIDS = {
    "c1 x c2 (ω = 0.5)": ("c1", C_VALUES, "c2", C_VALUES,
                          lambda x, y: (0.5, x, y)),
    "ω x c (c1 = c2 = c)": ("ω", W_VALUES_B, "c", C_VALUES,
                            lambda x, y: (x, y, y)),
}


# B단계 추가: c1 × c2 넓힌 격자 (기존 c1 × c2 격자를 모두 포함)
C1_WIDE = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
C2_WIDE = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
WIDE_KEY = "c1 x c2 wide (ω = 0.5)"
GRIDS[WIDE_KEY] = ("c1", C1_WIDE, "c2", C2_WIDE, lambda x, y: (0.5, x, y))


# B단계 추가 2: 세 개 같이 바꾸기 (ω마다 c1 × c2 5 × 5)
W_VALUES_3 = [0.1, 0.3, 0.5, 0.7, 0.9]


def grid3_conditions():
    conds = {}
    for w in W_VALUES_3:
        for c2 in C_VALUES:
            for c1 in C_VALUES:
                conds[cond_name(w, c1, c2)] = make_params(w, c1, c2)
    return conds


# B단계 추가 3: ω 0.1·0.3에서 넓히기
W_VALUES_3W = [0.1, 0.3]
C1_WIDE_3 = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
C2_WIDE_3 = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def grid3_wide_conditions():
    conds = {}
    for w in W_VALUES_3W:
        for c2 in C2_WIDE_3:
            for c1 in C1_WIDE_3:
                conds[cond_name(w, c1, c2)] = make_params(w, c1, c2)
    return conds


def summarize_grid3(rows, ws=W_VALUES_3, c1s=C_VALUES, c2s=C_VALUES,
                    title="실험 3 B단계 추가 2: ω × c1 × c2 (5 × 5 × 5)"):
    """ω마다 c1 × c2 표 두 개: 성공 수 (Sphere/Rastrigin/Ackley), 세 함수 평균 라운드 (O = 세 함수 100/100)."""
    print(f"\n=== {title} ===")
    print(f"  가로 = c1, 세로 = c2, 성공 기준 f < {SUCCESS_THRESHOLD}, {N_ITER}라운드")
    best_per_w = []
    for w in ws:
        stats = {(c1, c2): cond_stats(rows, cond_name(w, c1, c2)) for c2 in c2s for c1 in c1s}
        head = f"  {'c2 / c1':>8s}" + "".join(f"{c1:>14.1f}" for c1 in c1s)

        print(f"\n[ω = {w}]  성공 수 (Sphere/Rastrigin/Ackley)")
        print(head)
        for c2 in c2s:
            cells = ""
            for c1 in c1s:
                pf = stats[(c1, c2)][0]
                cells += f"{'/'.join(str(pf[f][0]) for f in FUNCS):>14s}"
            print(f"  {c2:>8.1f}{cells}")

        print(f"\n[ω = {w}]  세 함수 평균 라운드 (O = 세 함수 모두 100/100)")
        print(head)
        for c2 in c2s:
            cells = ""
            for c1 in c1s:
                _, all_100, m = stats[(c1, c2)]
                m_str = "-" if np.isnan(m) else f"{m:.1f}"
                cells += f"{m_str + (' O' if all_100 else '  '):>14s}"
            print(f"  {c2:>8.1f}{cells}")

        ok = [(m, c1, c2) for (c1, c2), (_, all_100, m) in stats.items() if all_100]
        if ok:
            m, c1, c2 = min(ok)
            best_per_w.append(f"  ω = {w}: 100/100 칸 {len(ok):>2d}개, 가장 빠른 조합 c1 {c1}, c2 {c2} ({m:.1f})")
        else:
            best_per_w.append(f"  ω = {w}: 100/100 칸 0개")

    print(f"\n[ω별 요약]")
    for line in best_per_w:
        print(line)


def grid_conditions(grid_key):
    _, xs, _, ys, to_wcc = GRIDS[grid_key]
    conds = {}
    for y in ys:
        for x in xs:
            w, c1, c2 = to_wcc(x, y)
            conds[cond_name(w, c1, c2)] = make_params(w, c1, c2)
    return conds


def stage_b_conditions():
    conds = {}
    for grid_key in GRIDS:
        conds.update(grid_conditions(grid_key))
    return conds


# ---------------------------------------------------------------------
# 요약: 파라미터 하나당 표 하나
# ---------------------------------------------------------------------

def cond_stats(rows, cond):
    """조건 하나의 함수별 (성공 수, 전체 수, 성공까지 평균 라운드)와 1등 규칙용 값."""
    per_func = {}
    for func in FUNCS:
        sel = [r for r in rows if r["condition"] == cond and r["func"] == func]
        hits = [int(r["hit_iter"]) for r in sel if r["hit_iter"] != ""]
        per_func[func] = (len(hits), len(sel), np.mean(hits) if hits else np.nan)
    all_100 = all(n_ok == n and n > 0 for n_ok, n, _ in per_func.values())
    mean_rounds = np.mean([m for _, _, m in per_func.values()])
    return per_func, all_100, mean_rounds


def summarize_sweep(key, rows):
    label = {"w": "ω (c1 = c2 = 1.5)", "c1": "c1 (ω = 0.5, c2 = 1.5)", "c2": "c2 (ω = 0.5, c1 = 1.5)"}[key]
    print(f"\n[{label} 바꾸기]  성공 수 / 성공까지 평균 라운드  (성공 기준 f < {SUCCESS_THRESHOLD}, {N_ITER}라운드)")
    head = "".join(f"{f:>22s}" for f in FUNCS)
    print(f"  {key:>5s}{head}{'세 함수 100/100':>16s}{'세 함수 평균 라운드':>18s}")
    for v in SWEEPS[key]:
        p = dict(BASE, **{key: v})
        per_func, all_100, mean_rounds = cond_stats(rows, cond_name(**p))
        cells = ""
        for func in FUNCS:
            n_ok, n, m = per_func[func]
            m_str = "-" if np.isnan(m) else f"{m:.1f}"
            cells += f"{f'{n_ok}/{n} · {m_str}':>22s}"
        mark = "O" if all_100 else "X"
        mr = "-" if np.isnan(mean_rounds) else f"{mean_rounds:.1f}"
        print(f"  {v:>5.1f}{cells}{mark:>16s}{mr:>18s}")


def summarize_grid(grid_key, rows):
    """격자 하나를 표로: 함수별 성공 수 표 3개 + 세 함수 평균 라운드 표 (O = 세 함수 모두 100/100)."""
    x_name, xs, y_name, ys, to_wcc = GRIDS[grid_key]
    stats = {(x, y): cond_stats(rows, cond_name(*to_wcc(x, y))) for y in ys for x in xs}

    print(f"\n[격자 {grid_key}]  가로 = {x_name}, 세로 = {y_name}  (성공 기준 f < {SUCCESS_THRESHOLD}, {N_ITER}라운드)")
    corner = f"{y_name} / {x_name}"
    head = f"  {corner:>10s}" + "".join(f"{x:>9.1f}" for x in xs)

    for func in FUNCS:
        print(f"\n  - {func} 성공 수 (/100)")
        print(head)
        for y in ys:
            cells = "".join(f"{stats[(x, y)][0][func][0]:>9d}" for x in xs)
            print(f"  {y:>10.1f}{cells}")

    print(f"\n  - 세 함수 평균 라운드 (성공한 run 기준, O = 세 함수 모두 100/100)")
    print(head)
    for y in ys:
        cells = ""
        for x in xs:
            _, all_100, m = stats[(x, y)]
            m_str = "-" if np.isnan(m) else f"{m:.1f}"
            cells += f"{m_str + (' O' if all_100 else '  '):>9s}"
        print(f"  {y:>10.1f}{cells}")


def rank_candidates(conds, rows, top=None):
    """1등 규칙: 세 함수 모두 100/100인 조합 중 세 함수 평균 라운드가 작은 순. top이면 상위 top개만."""
    cands = []
    for name in conds:
        _, all_100, mean_rounds = cond_stats(rows, name)
        if all_100:
            cands.append((mean_rounds, name))
    cands.sort()
    shown = cands if top is None else cands[:top]
    extra = "" if top is None else f", 상위 {top}개 / 전체 {len(cands)}개"
    print(f"\n[후보: 세 함수 모두 100/100인 조합, 세 함수 평균 라운드 순{extra}]")
    if not cands:
        print("  없음")
    for i, (m, name) in enumerate(shown, 1):
        print(f"  {i:>2d}. {name:22s} {m:.1f}")


if __name__ == "__main__":
    import sys

    # 실행: python exp_hyper.py       → 전부 실행 (끝난 조건은 건너뜀), 5 × 5 × 5 요약 + 전체 순위 출력
    #       python exp_hyper.py wide  → 넓힌 c1 × c2 격자 요약만 다시 출력 (실행 없음)
    #       python exp_hyper.py 3     → 5 × 5 × 5 요약만 다시 출력 (실행 없음)
    #       (기본 실행은 ω 0.1·0.3 넓힌 격자 요약 + 전체 순위를 출력)
    #       python exp_hyper.py A     → A단계 요약만 다시 출력 (실행 없음)
    #       python exp_hyper.py B     → B단계 처음 두 격자 요약만 다시 출력 (실행 없음)
    if len(sys.argv) > 1 and sys.argv[1] == "A":
        rows = load_runs(EXP_NAME)
        print(f"\n=== 실험 3 A단계: 하나씩 바꾸기 ===")
        for key in SWEEPS:
            summarize_sweep(key, rows)
        rank_candidates(stage_a_conditions(), rows)
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "B":
        rows = load_runs(EXP_NAME)
        print(f"\n=== 실험 3 B단계: 두 개씩 같이 바꾸기 ===")
        for grid_key in GRIDS:
            if grid_key != WIDE_KEY:
                summarize_grid(grid_key, rows)
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "wide":
        rows = load_runs(EXP_NAME)
        print(f"\n=== 실험 3 B단계 추가: c1 × c2 범위 넓히기 ===")
        summarize_grid(WIDE_KEY, rows)
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "3":
        rows = load_runs(EXP_NAME)
        summarize_grid3(rows)
        sys.exit()

    conds_a = stage_a_conditions()
    conds_b = {**stage_b_conditions(), **grid3_conditions(), **grid3_wide_conditions()}
    all_conds = {**conds_a, **conds_b}
    new_b = [n for n in conds_b if n not in conds_a]
    done = {r["condition"] for r in load_runs(EXP_NAME)}
    print(f"A단계 조건 {len(conds_a)}개 + B단계 조건 {len(conds_b)}개 (A와 겹치지 않는 조건 {len(new_b)}개)")
    print(f"이번에 새로 도는 조건: {len([n for n in all_conds if n not in done])}개, 함수 {len(FUNCS)}개 × seed 100")
    run_experiment(EXP_NAME, all_conds, funcs=FUNCS, seeds=range(100))

    rows = load_runs(EXP_NAME)
    summarize_grid3(rows, ws=W_VALUES_3W, c1s=C1_WIDE_3, c2s=C2_WIDE_3,
                    title="실험 3 B단계 추가 3: ω 0.1·0.3에서 c1 0.5~4.0 × c2 0.5~3.0")

    print(f"\n=== A + B 전체 ===")
    rank_candidates(all_conds, rows, top=10)
