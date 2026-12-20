"""
0단계: PSO 구현 검증

실행: python exp_stage0_sphere.py   (VS Code ▶ 버튼도 가능)
기본 설정(DEFAULT_PARAMS)으로 돌리며, 결과 파일은 만들지 않는다.
[FAIL]이 하나라도 나오면 다른 실험으로 넘어가지 않는다.
"""
import platform
import sys
import time

import numpy as np

from pso_core import DEFAULT_PARAMS, FUNCTIONS, SUCCESS_THRESHOLD, first_hit_iter, run_pso

N_SEEDS = 100   # 진행정리 기본 설정: seed 0~99


def check(name, ok):
    """확인 결과를 [PASS]/[FAIL]로 출력하고 결과를 돌려준다."""
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def main():
    results = []

    # ---------------------------------------------------------------
    print("=== 0. 실험 환경 (진행정리에 기록용) ===")
    print(f"  OS: {platform.platform()}")
    print(f"  CPU: {platform.processor() or platform.machine()}")
    print(f"  Python: {sys.version.split()[0]}, numpy: {np.__version__}")
    print(f"  기본 설정: {DEFAULT_PARAMS}")

    # ---------------------------------------------------------------
    print("\n=== 1. 목적 함수: (0, 0)에서 0인가 ===")
    origin = np.array([[0.0, 0.0]])
    for name, info in FUNCTIONS.items():
        value = info["f"](origin)[0]
        results.append(check(f"{name}(0, 0) = {value:.1e}", abs(value) < 1e-12))

    # ---------------------------------------------------------------
    print("\n=== 2. Sphere 한 번 실행 (seed 0) ===")
    r = run_pso("sphere", seed=0)
    h = r["history"]
    print(f"  best_f = {r['best_f']:.3e}")
    print(f"  best_x = {r['best_x']}")
    print(f"  history 처음 5개: {np.array2string(h[:5], precision=3)}")
    print(f"  history 마지막 5개: {np.array2string(h[-5:], precision=3)}")
    results.append(check(f"best_f < {SUCCESS_THRESHOLD}", r["best_f"] < SUCCESS_THRESHOLD))
    results.append(check("best_x가 (0, 0) 근처 (|x|, |y| < 0.01)", bool(np.all(np.abs(r["best_x"]) < 0.01))))
    results.append(check(f"history 길이 = n_iter + 1 = {DEFAULT_PARAMS['n_iter'] + 1}",
                         len(h) == DEFAULT_PARAMS["n_iter"] + 1))

    # ---------------------------------------------------------------
    print("\n=== 3. 구현 점검 (함수 3개 × seed 0~4) ===")
    mono_ok, repro_ok, bound_ok = True, True, True
    for name, info in FUNCTIONS.items():
        lb, ub = info["bounds"]
        for seed in range(5):
            a = run_pso(name, seed=seed, record_positions=True)
            b = run_pso(name, seed=seed)
            # gbest 기록이라 history는 줄거나 그대로여야 함 (커지면 pbest/gbest 갱신 버그)
            mono_ok &= bool(np.all(np.diff(a["history"]) <= 0))
            # 같은 seed면 결과가 완전히 같아야 함 (다르면 rng 말고 다른 난수를 쓰는 것)
            repro_ok &= bool(np.array_equal(a["history"], b["history"]))
            # clip 경계 처리라 모든 입자가 항상 범위 안에 있어야 함
            bound_ok &= bool(np.all((a["positions"] >= lb) & (a["positions"] <= ub)))
    results.append(check("history가 한 번도 커지지 않음 (단조감소)", mono_ok))
    results.append(check("같은 seed → 같은 결과 (재현성)", repro_ok))
    results.append(check("모든 라운드에서 입자가 탐색 범위 안", bound_ok))

    # ---------------------------------------------------------------
    print(f"\n=== 4. 기본 설정 성능 미리보기 (seed 0~{N_SEEDS - 1}) ===")
    print("  ※ 점검용. 리포트 수치는 이후 실험 csv에서 가져온다.")
    success_count = {}
    print(f"  {'함수':10s} {'성공':>8s} {'성공까지 평균(최소~최대)':>24s} {'최종 f 중앙값':>14s} {'최악':>10s} {'1회 시간':>9s}")
    for name in FUNCTIONS:
        best_fs, hits = [], []
        start = time.perf_counter()
        for seed in range(N_SEEDS):
            rr = run_pso(name, seed=seed)
            best_fs.append(rr["best_f"])
            hits.append(first_hit_iter(rr["history"]))
        per_run_ms = (time.perf_counter() - start) / N_SEEDS * 1000
        ok = [x for x in hits if x is not None]
        success_count[name] = len(ok)
        hit_str = f"{np.mean(ok):.1f} ({min(ok)}~{max(ok)})" if ok else "-"
        print(f"  {name:10s} {len(ok):>4d}/{N_SEEDS:<3d} {hit_str:>24s} "
              f"{np.median(best_fs):>14.2e} {np.max(best_fs):>10.2e} {per_run_ms:>7.1f}ms")
    results.append(check(f"Sphere는 {N_SEEDS}번 전부 성공", success_count["sphere"] == N_SEEDS))

    # ---------------------------------------------------------------
    print("\n=== 결과 ===")
    if all(results):
        print("  모든 점검 통과 → 0단계 완료, 1단계(설정 비교)로 넘어가도 됨")
    else:
        print("  [FAIL] 항목이 있음 → pso_core.py 확인 필요")


if __name__ == "__main__":
    main()
