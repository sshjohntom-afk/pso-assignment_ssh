"""
실험 1: 라운드 수는 몇이면 충분한가?

- 고정 ω (0.3 / 0.5 / 0.7 / 0.9): 1000라운드로 한 번씩 돌리고,
  history를 100·200·300·500·700·1000라운드에서 끊어 읽는다.
- LDIW (0.9 → 0.4): 라운드 수가 ω 감소 속도를 바꾸므로 200 / 300 / 500 / 1000을 각각 따로 돌린다.
- 나머지는 기본 설정 (입자 30, clip_v0, 속도 상한 없음, c1 = c2 = 1.5), 함수 3개 × seed 0~99
- [추가 1] ω 0.9가 1000라운드에서도 성공 수가 계속 늘어서, 3000라운드까지 흐름을 본다.
  (고정 ω라 앞 1000라운드는 fixed_w0.9_r1000과 같은 결과가 나와야 함)

실행: python exp_rounds.py
"""
from exp_runner import run_experiment, summarize, summarize_at_rounds
from pso_core import DEFAULT_PARAMS, FUNCTIONS

EXP_NAME = "exp1_rounds"
FUNCS = list(FUNCTIONS)

FIXED = {
    "fixed_w0.3_r1000": dict(DEFAULT_PARAMS, w=0.3, n_iter=1000),
    "fixed_w0.5_r1000": dict(DEFAULT_PARAMS, w=0.5, n_iter=1000),
    "fixed_w0.7_r1000": dict(DEFAULT_PARAMS, w=0.7, n_iter=1000),
    "fixed_w0.9_r1000": dict(DEFAULT_PARAMS, w=0.9, n_iter=1000),
}
LDIW = {
    "ldiw_r200":  dict(DEFAULT_PARAMS, w_schedule="ldiw", n_iter=200),
    "ldiw_r300":  dict(DEFAULT_PARAMS, w_schedule="ldiw", n_iter=300),
    "ldiw_r500":  dict(DEFAULT_PARAMS, w_schedule="ldiw", n_iter=500),
    "ldiw_r1000": dict(DEFAULT_PARAMS, w_schedule="ldiw", n_iter=1000),
}
CUTOFFS = [100, 200, 300, 500, 700, 1000]

# [추가 1] ω 0.9 장기 실행
EXTRA_W09 = {
    "fixed_w0.9_r3000": dict(DEFAULT_PARAMS, w=0.9, n_iter=3000),
}
CUTOFFS_LONG = [100, 200, 300, 500, 700, 1000, 1500, 2000, 2500, 3000]

if __name__ == "__main__":
    run_experiment(EXP_NAME, {**FIXED, **LDIW, **EXTRA_W09}, funcs=FUNCS, seeds=range(100))

    # 고정 ω: 라운드별로 끊어 읽기
    summarize_at_rounds(EXP_NAME, FIXED, FUNCS, CUTOFFS)
    # LDIW: 라운드 수마다 따로 돌린 결과
    summarize(EXP_NAME, LDIW, FUNCS)

    # [추가 1] ω 0.9 장기 실행: 3000라운드까지 끊어 읽기 + 3000라운드 기준 요약
    summarize_at_rounds(EXP_NAME, EXTRA_W09, FUNCS, CUTOFFS_LONG)
    summarize(EXP_NAME, EXTRA_W09, FUNCS)
