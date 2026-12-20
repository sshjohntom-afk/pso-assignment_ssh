"""
PSO 메인 코드 (hw4)

- 이 파일 하나만 메인으로 고정하고, 실험은 exp_*.py에서 import해서 돌린다.
- 파라미터를 바꿀 때는 DEFAULT_PARAMS를 직접 고치지 말고 복사본을 쓴다:
      params = dict(DEFAULT_PARAMS, w=0.7)
- 배열 모양 약속: 입자 N개, 차원 D=2
      X, V, pbest : (N, 2)
      pbest_f     : (N,)
      gbest       : (2,)

구현 순서: TODO 1 → 2 → 3 → (exp_stage0_sphere.py로 검증) → 나머지 [나중] 표시 항목
"""
import numpy as np


# =====================================================================
# 1. 목적 함수
#    입력 X: (N, 2) 배열  →  출력: (N,) 배열 (입자마다 f 값 하나)
#    for문 없이 numpy로 한 번에 계산하기. x = X[:, 0], y = X[:, 1]
# =====================================================================

def sphere(X):
    # TODO 1-1: f = x^2 + y^2
    x = X[:, 0]
    y = X[:, 1]
    f = x**2 + y**2
    return f


def rastrigin(X):
    # TODO 1-2: f = 20 + (x^2 - 10cos(2πx)) + (y^2 - 10cos(2πy))
    x = X[:, 0]
    y = X[:, 1]
    f = 20 + (x**2 - 10 * np.cos(2 * np.pi * x)) + (y**2 - 10 * np.cos(2 * np.pi * y))
    return f


def ackley(X):
    # TODO 1-3: 과제 원문 수식 그대로 (np.exp, np.sqrt, np.cos, np.e, np.pi)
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

# TODO 1-4: 세 함수 모두 (0, 0)에서 0이 나오는지 확인
#           예) sphere(np.array([[0.0, 0.0]]))  →  array([0.])


# =====================================================================
# 2. 기본 설정 (진행정리 3절 기준)
# =====================================================================

DEFAULT_PARAMS = dict(
    n_particles=30,        # 뼈대 임시값 (2단계에서 비교)
    n_iter=200,            # 뼈대 임시값, 아직 미정 (2단계에서 비교)
    w=0.5,                 # 과제 기본값
    c1=1.5,                # 과제 기본값
    c2=1.5,                # 과제 기본값
    w_schedule="fixed",    # "fixed" 또는 "ldiw"  [ldiw는 4단계]
    w_max=0.9,             # LDIW 시작값 [4단계]
    w_min=0.4,             # LDIW 끝값 [4단계]
    boundary="clip",       # 뼈대는 "clip"만 [2단계에서 다른 방식 추가]
    v_max_ratio=None,      # None이면 속도 상한 없음 [2단계에서 0.2 등 비교]
)

SUCCESS_THRESHOLD = 1e-4   # f < 1e-4 이면 성공


# =====================================================================
# 3. PSO 부품 함수
#    run_pso() 안에 다 넣지 않고 나눠두면, 나중에 LDIW·경계 처리·속도 상한을
#    추가할 때 run_pso()는 거의 안 건드리고 이 함수들만 고치면 된다.
# =====================================================================

def get_inertia(params, t):
    """t번째 반복에서 쓸 ω를 돌려준다."""
    # TODO 3-1: w_schedule == "fixed" 이면 params["w"] 그대로 돌려주기
    # TODO [4단계]: w_schedule == "ldiw" 이면
    #               w = w_max - (w_max - w_min) / n_iter * t
    if params["w_schedule"] == "fixed":
        return params["w"]
    elif params["w_schedule"] == "ldiw":
        w_max = params["w_max"]
        w_min = params["w_min"]
        n_iter = params["n_iter"]
        w = w_max - (w_max - w_min) / n_iter * t
        return w
    else:
        raise ValueError(f"Unknown w_schedule: {params['w_schedule']}")


def clamp_velocity(V, lb, ub, v_max_ratio):
    """속도 상한. v_max_ratio가 None이면 V를 그대로 돌려준다."""
    # TODO 3-2: v_max_ratio is None 이면 V 그대로 return
    # TODO [2단계]: v_max = v_max_ratio * (ub - lb), np.clip(V, -v_max, v_max)
    if v_max_ratio is None:
        return V
    else:
        v_max = v_max_ratio * (ub - lb)
        V_clamped = np.clip(V, -v_max, v_max)
        return V_clamped


def apply_boundary(X, V, lb, ub, method):
    """범위 밖으로 나간 입자 처리. (X, V)를 돌려준다."""
    # TODO 3-3: method == "clip" 이면 X = np.clip(X, lb, ub), V는 그대로
    # TODO [2단계]: "clip_v0" (clip + 밖으로 나갔던 축의 속도 0), "reflect" 등 추가
    #               힌트: 나갔던 칸 찾기 → out = (X < lb) | (X > ub)
    if method == "clip":
        X_clipped = np.clip(X, lb, ub)
        return X_clipped, V
    elif method == "clip_v0":
        X_clipped = np.clip(X, lb, ub)
        out = (X < lb) | (X > ub)
        V[out] = 0
        return X_clipped, V
    elif method == "clip_reflect":          # 위치는 clip, 속도는 반대로
        X_reflected = np.clip(X, lb, ub)
        out = (X < lb) | (X > ub)
        V[out] = -V[out]
        return X_reflected, V
    elif method == "reflect":               # 위치를 경계에서 거울처럼 접고, 속도도 반대로
        low = X < lb                        # 아래 경계로 나간 칸 (True/False 표)
        high = X > ub                       # 위 경계로 나간 칸
        X_reflected = X.copy()
        X_reflected[low] = 2 * lb - X_reflected[low]              # 힌트: 경계 lb를 기준으로 접기 → 2*lb - X
        X_reflected[high] = 2 * ub - X_reflected[high]            # 힌트: 경계 ub를 기준으로 접기
        X_reflected = np.clip(X_reflected, lb, ub)   # 안전장치: 너무 멀리 나가서 접어도 밖이면 경계에 붙이기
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

    반환값 예:
        {
            "best_f":    float,           # 마지막 f(gbest)
            "best_x":    (2,) 배열,       # 마지막 gbest 위치
            "history":   (n_iter+1,) 배열, # history[t] = t번째 반복 후 f(gbest), history[0]은 초기화 직후
            "positions": (n_iter+1, N, 2) 배열 또는 None  # 애니메이션용 [5단계]
        }
    """
    f = FUNCTIONS[func_name]["f"]
    lb, ub = FUNCTIONS[func_name]["bounds"]
    N = params["n_particles"]
    n_iter = params["n_iter"]

    # TODO 4-1: 난수 생성기 만들기 → rng = np.random.default_rng(seed)
    #           이후 난수는 전부 rng로만 뽑기 (np.random.rand 같은 전역 난수 쓰지 않기)

    # TODO 4-2: 초기화
    #   X = 범위 [lb, ub] 안 균등 무작위, 모양 (N, 2)   → rng.uniform(lb, ub, size=(N, 2))
    #   V = 0, 모양 (N, 2)                               → np.zeros((N, 2))

    # TODO 4-3: 첫 평가와 기록 초기화
    #   fx = f(X)
    #   pbest = X.copy(),  pbest_f = fx.copy()     (copy 안 하면 X가 바뀔 때 같이 바뀜!)
    #   gbest = pbest_f가 제일 작은 입자의 위치    → np.argmin
    #   history 리스트에 f(gbest) 첫 값 넣기
    #   (record_positions이면 positions 리스트에 X.copy() 넣기)

    # TODO 4-4: 반복문  for t in range(n_iter):
    #   a) w = get_inertia(params, t)
    #   b) r1, r2 = 0~1 난수, 모양 (N, 2)  → 축마다 따로 뽑기
    #   c) V = w*V + c1*r1*(pbest - X) + c2*r2*(gbest - X)
    #        (gbest는 (2,)라서 numpy가 30줄 전부에 자동으로 맞춰 계산해줌)
    #   d) V = clamp_velocity(V, lb, ub, params["v_max_ratio"])
    #   e) X = X + V
    #   f) X, V = apply_boundary(X, V, lb, ub, params["boundary"])
    #   g) fx = f(X)
    #   h) pbest 갱신: 좋아진 입자만 교체
    #        improved = fx < pbest_f
    #        pbest[improved] = X[improved],  pbest_f[improved] = fx[improved]
    #   i) gbest 갱신 (동기식: 30명 다 움직인 뒤 한 번에)
    #   j) history에 f(gbest) 추가 (record_positions이면 X.copy()도 추가)

    # TODO 4-5: 결과 dict 만들어서 return (history는 np.array로 바꾸기)
    raise NotImplementedError


# =====================================================================
# 5. 결과 정리용 도우미
# =====================================================================

def first_hit_iter(history, threshold=SUCCESS_THRESHOLD):
    """history가 처음으로 threshold 미만이 된 반복 번호. 끝까지 못 가면 None."""
    # TODO 5-1: np.where(history < threshold)[0] 활용
    raise NotImplementedError

if __name__ == "__main__":
    # 이 파일을 직접 실행할 때만 도는 테스트 (import할 때는 안 돎)
    print("Sphere function at (0, 0):", sphere(np.array([[0.0, 0.0]])))
    print("Rastrigin function at (0, 0):", rastrigin(np.array([[0.0, 0.0]])))
    print("Ackley function at (0, 0):", ackley(np.array([[0.0, 0.0]])))