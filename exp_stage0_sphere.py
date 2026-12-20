"""
0단계: Sphere로 PSO 구현 검증

실행: python exp_stage0_sphere.py
여기서 이상하면 다른 실험으로 넘어가지 않는다.
"""
import numpy as np
from pso_core import run_pso, DEFAULT_PARAMS, FUNCTIONS, first_hit_iter


def main():
    # TODO 0-1: 함수 3개가 (0, 0)에서 0인지 출력해서 확인
    #   for name, info in FUNCTIONS.items(): ...

    # TODO 0-2: Sphere를 seed=0으로 한 번 돌리고 출력
    #   best_f, best_x, history 처음 5개와 마지막 5개
    #   기대: best_f가 0에 아주 가까움, best_x가 (0, 0) 근처

    # TODO 0-3: history가 한 번도 커지지 않는지 확인 (gbest 기록이라 줄거나 그대로여야 함)
    #   np.all(np.diff(history) <= 0)  → False면 pbest/gbest 갱신 쪽 버그

    # TODO 0-4: 같은 seed로 두 번 돌려 결과가 똑같은지 확인 (재현성)
    #   다르면 rng 말고 다른 난수를 쓰고 있는 것

    # TODO 0-5: seed 0~4로 돌려 best_f와 first_hit_iter 비교 출력
    #   기대: seed마다 값은 조금씩 다르지만 전부 성공(f < 1e-4)

    # TODO 0-6 (선택): Rastrigin, Ackley도 seed=0으로 한 번씩 돌려 결과 확인
    pass


if __name__ == "__main__":
    main()
