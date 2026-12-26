# PSO (Particle Swarm Optimization) 구현

PSO를 numpy로 직접 구현해 세 함수의 최솟값(0, 0) / f = 0을 찾고, 하이퍼파라미터에 따라 결과가 어떻게 달라지는지 비교한 과제입니다.

> 가장 낮은 곳을, 어떻게 하면 **확실하면서도 빠르게** 찾을 수 있을까?

- **확실함**: seed를 바꿔 100번 돌렸을 때 성공한 횟수
- **빠르기**: 성공할 때까지 걸린 라운드 수 (성공한 seed만의 평균)
- **성공**: 입자 30개 중 하나라도 f < 0.0001인 곳을 찾으면 성공

## 발표자료

- [피그마 원본 보기](https://www.figma.com/design/TiDujn1L0cz6kTOUthMmWw) (보기 전용, 36쪽)
- [발표 화면으로 보기](https://www.figma.com/proto/TiDujn1L0cz6kTOUthMmWw?page-id=0%3A1&node-id=1-2&scaling=contain) (28, 30, 36쪽의 애니메이션이 움직이고, 방향키로 넘길 수 있습니다)

## 실행 방법

### 1. 환경 만들기

```bash
conda create -n pso python=3.12
conda activate pso
pip install numpy matplotlib
```

### 2. 구현 확인

```bash
python exp_stage0_sphere.py
```

### 3. 실험

아래 순서대로 실행합니다. 뒤의 실험이 앞의 결과를 읽는 경우가 있습니다.

```bash
python exp_rounds.py
python exp_ldiw.py
python exp_hyper.py
python exp_hyper_c.py
python exp_hyper_c.py final
python exp_particles.py
python exp_particles2.py
python exp_all_reach.py
```

| 파일 | 내용 |
|---|---|
| `exp_rounds.py` | 라운드 수는 몇이면 충분한가 |
| `exp_ldiw.py` | LDIW와 고정 ω 비교 |
| `exp_hyper.py` | ω, c1, c2를 하나씩, 두 개씩, 세 개 같이 바꾸기 |
| `exp_hyper_c.py` | 상위 조합을 다른 seed로 재확인 |
| `exp_particles.py`, `exp_particles2.py` | 입자 수 비교, 입자가 적을 때 추가 실험 |
| `exp_all_reach.py` | 부록: 입자 30개가 모두 바닥에 도달하는지 확인 |

결과는 `results/<실험 이름>/runs.csv`에 저장됩니다. 라운드별 기록(`history/*.npy`)은 용량이 커서 저장소에 올리지 않았으므로, 그래프를 다시 그리려면 실험을 먼저 실행해야 합니다.

### 4. 그래프와 애니메이션

```bash
python plot_functions.py
python plot_results.py
python plot_exp3.py
python animate.py
python animate_3d.py
python animate_all.py
```

그림은 `results/figures/`에 저장됩니다.

## 코드 구조

| 파일 | 역할 |
|---|---|
| `pso_core.py` | 메인 코드. 목적 함수, 기본 설정, PSO 실행 함수 `run_pso` |
| `exp_runner.py` | 여러 조건과 seed를 돌리고 결과를 저장하는 공통 실행기 |
| `exp_*.py` | 실험별 조건 |
| `plot_*.py` | 저장된 결과로 그래프 그리기 |
| `animate.py`, `animate_3d.py` | 입자 움직임 애니메이션 |
| `animate_all.py` | 부록: 입자 30개가 모두 바닥에 모이는 애니메이션 (ω 0.9와 LDIW 비교) |

`pso_core.py`는 고정해 두고, 실험 파일에서 불러와 파라미터만 바꿔 사용합니다.

```python
from pso_core import DEFAULT_PARAMS, run_pso

params = dict(DEFAULT_PARAMS, n_iter=2000, w=0.3, c1=3.0, c2=1.0)
result = run_pso("rastrigin", params=params, seed=0)
print(result["best_f"], result["best_x"])
```

## 실험 설정

| 설정 | 값 |
|---|---|
| 하이퍼파라미터 기본값 | ω 0.5, c1 1.5, c2 1.5 (과제 기본값) |
| 처음 위치 / 처음 속도 | 범위 안에서 무작위 / 0 |
| r1, r2 | 입자마다, 축마다 따로 뽑기 |
| 입자 수 | 30 |
| 경계 처리 | 경계로 되돌리고, 나간 방향의 속도는 0 |
| 속도 상한 | 없음 |
| 라운드 수 | 고정 ω는 2000, LDIW는 Iter_max마다 따로 실행 |

## 결과 요약

seed 0~99, 입자 30개. Sphere와 Ackley는 네 방법 모두 100/100입니다.

| 방법 | Rastrigin 성공 수 | 성공까지 평균 라운드 (세 함수 평균) |
|---|---|---|
| 기본값 (ω 0.5, c1 1.5, c2 1.5) | 93 / 100 | 26.5 |
| ω 0.9 (c1, c2는 기본값) | 100 / 100 | 362.1 |
| LDIW (ω 0.9 → 0.4, Iter_max = 200) | 100 / 100 | 72.8 |
| **최종 조합 (ω 0.3, c1 3.0, c2 1.0)** | **100 / 100** | **21.4** |

최종 조합은 seed 0부터 299까지 300번에서도 세 함수 모두 성공했습니다. 다른 seed(100부터 199까지)에서는 최종 조합 24.1, 기본값 25.8라운드로 속도 차이는 작았습니다.

## 실험 환경

Apple M5, 메모리 16GB, macOS 26.7.3, Python 3.12.16, numpy 2.5.5
