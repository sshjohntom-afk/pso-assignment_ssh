"""
PSO 메인 코드 (hw4)

- 이 파일 하나만 메인으로 고정하고, 실험은 exp_*.py에서 import해서 돌린다.
- 파라미터를 바꿀 때는 DEFAULT_PARAMS를 직접 고치지 말고 복사본을 쓴다:
      params = dict(DEFAULT_PARAMS, w=0.7)
- 배열 모양 약속: 입자 N개, 차원 D=2
      X, V, pbest : (N, 2)
      pbest_f     : (N,)
      gbest       : (2,)
"""
import numpy as np


# =====================================================================
# 1. 목적 함수
#    입력 X: (N, 2) 배열  →  출력: (N,) 배열 (입자마다 f 값 하나)
# =====================================================================

def sphere(X):
    # f = x^2 + y^2
    x = X[:, 0]
    y = X[:, 1]
    f = x**2 + y**2
    return f


def rastrigin(X):
    # f = 20 + (x^2 - 10cos(2πx)) + (y^2 - 10cos(2πy))
    x = X[:, 0]
    y = X[:, 1]
    f = 20 + (x**2 - 10 * np.cos(2 * np.pi * x)) + (y**2 - 10 * np.cos(2 * np.pi * y))
    return f


def ackley(X):
    # f = -20·exp(-0.2·sqrt(0.5(x^2+y^2))) - exp(0.5(cos2πx + cos2πy)) + e + 20
    x = X[:, 0]
    y = X[:, 1]
    term1 = -0.2 * np.sqrt(0.5 * (x**2 + y**2))
    term2 = 0.5 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y))
    f = -20 * np.exp(term1) - np.exp(term2) + np.e + 20
    return f


# 함수 이름으로 함수와 탐색 범위를 찾기 위한 표
FUNCTIONS = {
    "sphere":    {"f": sphere,    "bounds": (-5.0, 5.0)},
    "rastrigin": {"f": rastrigin, "bounds": (-5.12, 5.12)},
    "ackley":    {"f": ackley,    "bounds": (-4.0, 4.0)},
}


# =====================================================================
# 2. 기본 설정
# =====================================================================

DEFAULT_PARAMS = dict(
    n_particles=30,        # 임시값 (2단계에서 확정)
    n_iter=200,            # 임시값 (2단계에서 확정)
    w=0.5,                 # 과제 기본값
    c1=1.5,                # 과제 기본값
    c2=1.5,                # 과제 기본값
    w_schedule="fixed",    # "fixed" 또는 "ldiw"
    w_max=0.9,             # LDIW 시작값
    w_min=0.4,             # LDIW 끝값
    boundary="clip_v0",    # "clip", "clip_v0", "clip_reflect", "reflect" (일단 clip_v0로 고정, 근거 보강 예정)
    v_max_ratio=None,      # None이면 속도 상한 없음, 숫자면 범위 × 비율 (일단 없음으로 고정, 근거 보강 예정)
)

SUCCESS_THRESHOLD = 1e-4   # f < 1e-4 이면 성공


# =====================================================================
# 3. PSO 부품 함수
#    LDIW·속도 상한·경계 처리를 바꿀 때 run_pso()는 안 건드리고 여기만 고친다.
# =====================================================================

def get_inertia(params, t):
    """t번째 반복에서 쓸 ω를 돌려준다."""
    if params["w_schedule"] == "fixed":
        return params["w"]
    elif params["w_schedule"] == "ldiw":
        # ω = ω_max - (ω_max - ω_min) / Iter_max × t
        w_max = params["w_max"]
        w_min = params["w_min"]
        n_iter = params["n_iter"]
        w = w_max - (w_max - w_min) / n_iter * t
        return w
    else:
        raise ValueError(f"Unknown w_schedule: {params['w_schedule']}")


def clamp_velocity(V, lb, ub, v_max_ratio):
    """속도 상한. v_max_ratio가 None이면 V를 그대로 돌려준다."""
    if v_max_ratio is None:
        return V
    else:
        v_max = v_max_ratio * (ub - lb)
        V_clamped = np.clip(V, -v_max, v_max)
        return V_clamped


def apply_boundary(X, V, lb, ub, method):
    """범위 밖으로 나간 입자 처리. (X, V)를 돌려준다."""
    if method == "clip":                    # 위치만 경계에 붙이기
        X_clipped = np.clip(X, lb, ub)
        return X_clipped, V
    elif method == "clip_v0":               # 위치는 clip, 나갔던 축의 속도는 0
        X_clipped = np.clip(X, lb, ub)
        out = (X < lb) | (X > ub)           # clip 전의 X로 나갔던 칸 찾기
        V[out] = 0
        return X_clipped, V
    elif method == "clip_reflect":          # 위치는 clip, 속도는 반대로
        X_reflected = np.clip(X, lb, ub)
        out = (X < lb) | (X > ub)
        V[out] = -V[out]
        return X_reflected, V
    elif method == "reflect":               # 위치를 경계에서 거울처럼 접고, 속도도 반대로
        low = X < lb                        # 아래 경계로 나간 칸
        high = X > ub                       # 위 경계로 나간 칸
        X_reflected = X.copy()
        X_reflected[low] = 2 * lb - X_reflected[low]
        X_reflected[high] = 2 * ub - X_reflected[high]
        X_reflected = np.clip(X_reflected, lb, ub)   # 접어도 밖이면 경계에 붙이기
        out = low | high
        V[out] = -V[out]
        return X_reflected, V
    else:
        raise ValueError(f"Unknown boundary method: {method}")


# =====================================================================
# 4. PSO 한 번 실행
# =====================================================================

def run_pso(func_name, params=DEFAULT_PARAMS, seed=0, record_positions=False):
    """
    PSO를 한 번 돌리고 결과를 dict로 돌려준다.

    반환값:
        {
            "best_f":    float,            # 마지막 f(gbest)
            "best_x":    (2,) 배열,        # 마지막 gbest 위치
            "history":   (n_iter+1,) 배열, # history[t] = t번째 반복 후 f(gbest), history[0]은 초기화 직후
            "positions": (n_iter+1, N, 2) 배열 또는 None  # 애니메이션용
        }
    """
    f = FUNCTIONS[func_name]["f"]
    lb, ub = FUNCTIONS[func_name]["bounds"]
    N = params["n_particles"]
    n_iter = params["n_iter"]

    # 난수는 전부 이 rng로만 뽑는다 (같은 seed → 같은 결과)
    rng = np.random.default_rng(seed)

    # 초기화: 위치는 범위 안 균등 무작위, 속도는 0
    X = rng.uniform(lb, ub, size=(N, 2))
    V = np.zeros((N, 2))

    # 첫 평가와 기록 초기화 (copy 안 하면 원본이 바뀔 때 같이 바뀜)
    fx = f(X)
    pbest = X.copy()
    pbest_f = fx.copy()
    gbest_index = np.argmin(pbest_f)
    gbest = pbest[gbest_index].copy()
    history = [pbest_f[gbest_index]]
    positions = [X.copy()] if record_positions else None

    for t in range(n_iter):
        w = get_inertia(params, t)
        r1 = rng.uniform(0, 1, size=(N, 2))   # 입자·축마다 따로 뽑기
        r2 = rng.uniform(0, 1, size=(N, 2))
        V = w * V + params["c1"] * r1 * (pbest - X) + params["c2"] * r2 * (gbest - X)
        V = clamp_velocity(V, lb, ub, params["v_max_ratio"])
        X = X + V
        X, V = apply_boundary(X, V, lb, ub, params["boundary"])
        fx = f(X)

        # pbest 갱신: 좋아진 입자만 교체
        improved = fx < pbest_f
        pbest[improved] = X[improved]
        pbest_f[improved] = fx[improved]

        # gbest 갱신 (동기식: 모든 입자가 움직인 뒤 한 번에)
        gbest_index = np.argmin(pbest_f)
        gbest = pbest[gbest_index].copy()

        history.append(pbest_f[gbest_index])
        if record_positions:
            positions.append(X.copy())

    result = {
        "best_f": pbest_f[gbest_index],
        "best_x": gbest,
        "history": np.array(history),
        "positions": np.array(positions) if record_positions else None,
    }
    return result


# =====================================================================
# 5. 결과 정리용 도우미
# =====================================================================

def first_hit_iter(history, threshold=SUCCESS_THRESHOLD):
    """history가 처음으로 threshold 미만이 된 반복 번호. 끝까지 못 가면 None."""
    history = np.asarray(history)
    indices = np.where(history < threshold)[0]
    if len(indices) > 0:
        return indices[0]
    else:
        return None


if __name__ == "__main__":
    # 이 파일을 직접 실행할 때만 도는 테스트 (import할 때는 안 돎)
    print("Sphere function at (0, 0):", sphere(np.array([[0.0, 0.0]])))
    print("Rastrigin function at (0, 0):", rastrigin(np.array([[0.0, 0.0]])))
    print("Ackley function at (0, 0):", ackley(np.array([[0.0, 0.0]])))
