"""
공통 실험 실행기

실험 파일(exp_*.py)은 "어떤 조건을 비교할지"만 정하고 run_experiment()를 부른다.
이 파일이 하는 일:
  1. 조건 × 함수 × seed를 전부 돌린다
  2. run마다 결과를 results/<실험이름>/runs.csv 에 한 줄씩 저장한다
  3. 조건·함수별 수렴 기록(history)을 results/<실험이름>/history/ 에 .npy로 저장한다
  4. 이미 끝난 (조건, 함수)는 건너뛴다 → 조건을 추가하고 다시 실행하면 새 조건만 돈다
  5. 끝나면 요약표를 출력한다

규칙: 이미 돌린 조건 이름의 파라미터는 바꾸지 않는다.
      바꾸면 에러로 멈춘다. 값을 바꾸고 싶으면 새 이름으로 조건을 추가한다.
"""
import csv
import os
import time

import numpy as np

from pso_core import FUNCTIONS, SUCCESS_THRESHOLD, first_hit_iter, run_pso

RESULTS_DIR = "results"
PARAM_KEYS = ["n_particles", "n_iter", "w", "c1", "c2", "w_schedule",
              "w_max", "w_min", "boundary", "v_max_ratio"]
CSV_FIELDS = (["condition", "func", "seed"] + PARAM_KEYS +
              ["best_f", "best_x0", "best_x1", "success", "hit_iter", "time_ms"])


# ---------------------------------------------------------------------
# 저장·불러오기
# ---------------------------------------------------------------------

def _paths(exp_name):
    exp_dir = os.path.join(RESULTS_DIR, exp_name)
    return exp_dir, os.path.join(exp_dir, "runs.csv"), os.path.join(exp_dir, "history")


def load_runs(exp_name):
    """runs.csv를 읽어 dict 리스트로 돌려준다. 없으면 빈 리스트."""
    _, csv_path, _ = _paths(exp_name)
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def load_history(exp_name, condition, func):
    """(seed 수, n_iter+1) 모양의 history 배열. 행 순서는 seeds 순서."""
    _, _, hist_dir = _paths(exp_name)
    return np.load(os.path.join(hist_dir, f"{condition}__{func}.npy"))


def _param_str(params):
    return {k: str(params[k]) for k in PARAM_KEYS}


# ---------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------

def run_experiment(exp_name, conditions, funcs=tuple(FUNCTIONS), seeds=range(100)):
    """
    conditions: {"조건 이름": params dict, ...}
    funcs:      돌릴 함수 이름들
    seeds:      seed 목록 (기본 0~99)
    """
    seeds = list(seeds)
    exp_dir, csv_path, hist_dir = _paths(exp_name)
    os.makedirs(hist_dir, exist_ok=True)

    existing = load_runs(exp_name)

    # 규칙 확인: 같은 조건 이름인데 파라미터가 바뀌었으면 멈춤
    saved_params = {}
    for row in existing:
        saved_params.setdefault(row["condition"], {k: row[k] for k in PARAM_KEYS})
    for name, params in conditions.items():
        if name in saved_params and saved_params[name] != _param_str(params):
            raise ValueError(
                f"조건 '{name}'의 파라미터가 예전 실행과 다릅니다. 새 이름으로 조건을 추가하세요.\n"
                f"  예전: {saved_params[name]}\n  지금: {_param_str(params)}")

    done = {(r["condition"], r["func"], int(r["seed"])) for r in existing}
    new_file = not os.path.exists(csv_path)

    total_start = time.perf_counter()
    with open(csv_path, "a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()

        for name, params in conditions.items():
            for func in funcs:
                hist_path = os.path.join(hist_dir, f"{name}__{func}.npy")
                if all((name, func, s) in done for s in seeds) and os.path.exists(hist_path):
                    print(f"  [건너뜀] {name} / {func} (이미 완료)")
                    continue

                histories = []
                start = time.perf_counter()
                for seed in seeds:
                    t0 = time.perf_counter()
                    r = run_pso(func, params=params, seed=seed)
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    hit = first_hit_iter(r["history"])
                    row = {"condition": name, "func": func, "seed": seed, **_param_str(params),
                           "best_f": repr(float(r["best_f"])),
                           "best_x0": repr(float(r["best_x"][0])),
                           "best_x1": repr(float(r["best_x"][1])),
                           "success": int(r["best_f"] < SUCCESS_THRESHOLD),
                           "hit_iter": "" if hit is None else int(hit),
                           "time_ms": f"{elapsed_ms:.3f}"}
                    if (name, func, seed) not in done:
                        writer.writerow(row)
                    histories.append(r["history"])
                fp.flush()
                np.save(hist_path, np.array(histories))
                print(f"  [완료]   {name} / {func}  ({time.perf_counter() - start:.1f}s)")

    print(f"\n전체 실행 시간: {time.perf_counter() - total_start:.1f}s")
    print(f"저장 위치: {exp_dir}/")


# ---------------------------------------------------------------------
# 요약
# ---------------------------------------------------------------------

def summarize(exp_name, conditions=None, funcs=None):
    """조건·함수별 요약표 출력: 성공 수, 성공까지 라운드, 최종 f 중앙값·최악."""
    rows = load_runs(exp_name)
    conds = list(conditions) if conditions else list(dict.fromkeys(r["condition"] for r in rows))
    funcs = list(funcs) if funcs else list(dict.fromkeys(r["func"] for r in rows))

    print(f"\n=== 요약: {exp_name} (성공 기준 f < {SUCCESS_THRESHOLD}) ===")
    for func in funcs:
        print(f"\n[{func}]")
        print(f"  {'조건':22s} {'성공':>8s} {'성공까지 평균(최소~최대)':>22s} {'최종 f 중앙값':>14s} {'최악':>10s}")
        for cond in conds:
            sel = [r for r in rows if r["condition"] == cond and r["func"] == func]
            if not sel:
                continue
            bf = np.array([float(r["best_f"]) for r in sel])
            hits = [int(r["hit_iter"]) for r in sel if r["hit_iter"] != ""]
            hit_str = f"{np.mean(hits):.1f} ({min(hits)}~{max(hits)})" if hits else "-"
            print(f"  {cond:22s} {len(hits):>4d}/{len(sel):<3d} {hit_str:>22s} "
                  f"{np.median(bf):>14.2e} {np.max(bf):>10.2e}")


def summarize_at_rounds(exp_name, conditions, funcs, cutoffs):
    """
    history를 중간에서 끊어 읽은 요약 (고정 ω용).
    "c라운드에서 멈췄다면 몇 번 성공했을까?"를 cutoffs마다 보여준다.
    """
    print(f"\n=== 라운드별 성공 수: {exp_name} (성공 기준 f < {SUCCESS_THRESHOLD}) ===")
    header = "".join(f"{c:>9d}" for c in cutoffs)
    for func in funcs:
        print(f"\n[{func}]  라운드 →")
        print(f"  {'조건':22s}{header}")
        for cond in conditions:
            H = load_history(exp_name, cond, func)
            cells = "".join(f"{int(np.sum(H[:, c] < SUCCESS_THRESHOLD)):>5d}/{H.shape[0]:<3d}"
                            for c in cutoffs if c < H.shape[1])
            print(f"  {cond:22s}{cells}")
        print(f"  {'(중앙값 f)':22s}")
        for cond in conditions:
            H = load_history(exp_name, cond, func)
            cells = "".join(f"{np.median(H[:, c]):>9.1e}" for c in cutoffs if c < H.shape[1])
            print(f"  {cond:22s}{cells}")
