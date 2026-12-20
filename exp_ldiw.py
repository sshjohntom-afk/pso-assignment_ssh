"""
실험 2: LDIW vs 고정 ω — 같은 라운드 범위에서 수렴 속도 비교

- LDIW (0.9 → 0.4): Iter_max(라운드 수)가 ω 감소 속도를 바꾸므로 200 / 500 / 1000 / 2000을 각각 따로 돌린다.
- 고정 ω: LDIW의 끝값 0.4, 과제 기본값 0.5, 시작값 0.9를 2000라운드로 한 번씩 돌리고,
  각 Iter_max 시점(200 / 500 / 1000 / 2000)에서 끊어 읽어 같은 라운드 범위로 비교한다.
- [추가 2] 200 이상에서는 전부 100/100이라, 더 짧은 Iter_max(30 / 50 / 75 / 100 / 150)에서도 비교한다.
- 나머지는 기본 설정 (입자 30, clip_v0, 속도 상한 없음, c1 = c2 = 1.5), 함수 3개 × seed 0~99

실행: python exp_ldiw.py
"""
import numpy as np

from exp_runner import load_history, run_experiment, summarize_at_rounds
from pso_core import DEFAULT_PARAMS, FUNCTIONS, SUCCESS_THRESHOLD, first_hit_iter

EXP_NAME = "exp2_ldiw"
FUNCS = list(FUNCTIONS)
ITER_MAXES = [200, 500, 1000, 2000]

LDIW = {f"ldiw_r{T}": dict(DEFAULT_PARAMS, w_schedule="ldiw", n_iter=T) for T in ITER_MAXES}

# [추가 2] 짧은 Iter_max
SHORT_ITER_MAXES = [30, 50, 75, 100, 150]
LDIW_SHORT = {f"ldiw_r{T}": dict(DEFAULT_PARAMS, w_schedule="ldiw", n_iter=T) for T in SHORT_ITER_MAXES}
FIXED = {
    "fixed_w0.4_r2000": dict(DEFAULT_PARAMS, w=0.4, n_iter=2000),
    "fixed_w0.5_r2000": dict(DEFAULT_PARAMS, w=0.5, n_iter=2000),
    "fixed_w0.9_r2000": dict(DEFAULT_PARAMS, w=0.9, n_iter=2000),
}


def stats_until(H, T):
    """history 배열 H (seed 수, 라운드+1)를 T라운드까지만 봤을 때의 성공 수, 성공까지 라운드, 중앙값 f."""
    H = H[:, :T + 1]
    hits = [first_hit_iter(h) for h in H]
    ok = [h for h in hits if h is not None]
    hit_str = f"{np.mean(ok):.1f} ({min(ok)}~{max(ok)})" if ok else "-"
    return len(ok), H.shape[0], hit_str, np.median(H[:, -1])


def compare(iter_maxes=ITER_MAXES):
    print(f"\n=== LDIW vs 고정 ω: 같은 라운드 범위 비교 (성공 기준 f < {SUCCESS_THRESHOLD}) ===")
    print("  고정 ω는 2000라운드 결과를 T라운드에서 끊어 읽은 값")
    for func in FUNCS:
        print(f"\n[{func}]")
        for T in iter_maxes:
            print(f"  -- 라운드 범위 0~{T} --")
            print(f"  {'조건':20s} {'성공':>8s} {'성공까지 평균(최소~최대)':>22s} {f'{T}라운드 중앙값 f':>16s}")
            rows = [(f"LDIW (Iter_max={T})", load_history(EXP_NAME, f"ldiw_r{T}", func))]
            rows += [(f"고정 ω={name.split('_w')[1].split('_')[0]}", load_history(EXP_NAME, name, func))
                     for name in FIXED]
            for label, H in rows:
                n_ok, n, hit_str, med = stats_until(H, T)
                print(f"  {label:20s} {n_ok:>4d}/{n:<3d} {hit_str:>22s} {med:>16.2e}")


# [추가 1] 200라운드 아래 구간을 촘촘하게 끊어 읽기 (새로 돌리지 않고 저장된 history 사용)
EARLY_CUTOFFS = [10, 20, 30, 40, 50, 75, 100, 125, 150, 175, 200]


def ldiw_w_table(cutoffs):
    """각 Iter_max의 LDIW가 해당 라운드에서 쓰는 ω 값 (식: ω = 0.9 - 0.5 / Iter_max × t)."""
    print("\n=== 참고: LDIW의 라운드별 ω 값 ===")
    print(f"  {'Iter_max':10s}" + "".join(f"{c:>7d}" for c in cutoffs))
    for T in ITER_MAXES:
        p = LDIW[f"ldiw_r{T}"]
        ws = [p["w_max"] - (p["w_max"] - p["w_min"]) / T * c for c in cutoffs]
        print(f"  {T:<10d}" + "".join(f"{w:>7.3f}" for w in ws))


if __name__ == "__main__":
    run_experiment(EXP_NAME, {**LDIW, **LDIW_SHORT, **FIXED}, funcs=FUNCS, seeds=range(100))
    compare()

    # [추가 1]
    ldiw_w_table(EARLY_CUTOFFS)
    summarize_at_rounds(EXP_NAME, {**LDIW, **FIXED}, FUNCS, EARLY_CUTOFFS)

    # [추가 2] 짧은 Iter_max 비교
    compare(SHORT_ITER_MAXES)
