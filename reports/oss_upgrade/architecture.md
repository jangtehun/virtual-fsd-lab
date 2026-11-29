# JS ↔ Python 최소 연결 구조

## 1. 구성

```
Python (학습)                                   Node (기존 시뮬레이터, 수정 없음)
┌──────────────────────────────┐   stdin/stdout  ┌───────────────────────────────────┐
│ SB3 PPO / RecurrentPPO       │  한 줄 = JSON   │ scripts/bridge/env-server.mjs     │
│  └ VFSDVecEnv (python/vfsd)  │ ──────────────► │  DrivingEnv × n (src/rl/env.js)    │
│     워커 K개 × 환경 n개       │ ◄────────────── │  ObsNorm(모델 JSON의 obsNorm) 적용 │
│     학습 시드 표본기          │  관측 = float32 │  물리·센서·시나리오·보상·종료 그대로 │
└──────────────────────────────┘  원본 비트 b64  └───────────────────────────────────┘
```

- **통신:** subprocess 표준입출력 + 줄 단위 JSON.
  - WebSocket보다 단순하고, 같은 PC에서 처리량이 충분하다(검증 7).
  - 관측은 Float32Array 바이트를 base64로 보내 **정밀도 손실이 없다**.
  - 행동은 JSON double이다.
- **JS → Python:** 관측(정규화 후 135차원), 보상, `terminated`(실패·종료), `truncated`(시간 초과), 종료 원인, 시뮬레이터 시각. 선택적으로 특권 상태 9차원.
- **Python → JS:** [조향, 종방향] 2차원(기존 행동 공간). 종방향 ×7 m/s² 요청을 env가 throttle·brake로 변환한다(기존과 같음).
- **병렬:** Node 프로세스 K개에 요청을 먼저 모두 보내고 응답을 나중에 받는다(파이프라인). 한 프로세스가 환경 n개를 한 번의 왕복으로 진행한다.
- **자동 리셋:** VecEnv가 종료된 환경을 바로 리셋한다. 종료 관측은 `info['terminal_observation']`, 시간 초과는 `TimeLimit.truncated`로 넘긴다(SB3 규약).
- **시드:** `vfsd/seeds.py`.
  - 학습은 1~800000에서 검증(500000~500019)·모니터(850000~850009)·평가(900000~900049)를 뺀 시드만 쓴다.
  - 사용한 시드는 `episode_log`에 전부 남긴다.
  - 블라인드 시험 시드는 `experiment_protocol.md` §2에 둔다.

## 2. 파일

| 파일 | 역할 |
|---|---|
| `scripts/bridge/env-server.mjs` | Node 환경 서버(make·info·reset·step·policy·close) |
| `scripts/bridge/ref-rollout.mjs` | 검증용 JS 단독 주행(행동 열 재생 / 기존 정책) |
| `python/vfsd/bridge.py` | `NodeWorker`(RPC·파이프라인 송수신) |
| `python/vfsd/vec_env.py` | `VFSDVecEnv`(SB3 VecEnv) |
| `python/vfsd/seeds.py` | 시드 범위·학습 시드 표본기 |
| `python/vfsd/policy_io.py` | TF.js 모델 JSON 읽기, JS와 같은 순서의 정확 복제 순전파 |
| `python/tests/smoke_bridge.py` | 연결 검증 1~7 → `smoke/bridge.json` |
| `python/tests/smoke_sb3.py` | SB3 웜스타트·LSTM 상태·소규모 학습·재개 → `smoke/sb3.json` |
| `python/requirements.txt` | 검증한 버전 |

## 3. 검증 결과 요약 (`smoke/*.json`, 전부 통과)

| # | 검증 | 결과 |
|---|---|---|
| 1 | 같은 시드·같은 행동 열 반복 → 결과 재현 | L2·L3·L5 단계별 관측 해시·보상·종료 동일 |
| 2 | Python 경유 vs JS 단독(같은 행동 열) | 단계별 관측 해시·보상 동일 |
| 3 | 행동 범위·단위 | 범위 밖 1.2 = 1.0(env 클램프), 종방향 1.0 = +7 m/s² 요청 |
| 4 | 정규화 | JS 정규화 = Python에서 같은 식 적용(200단계 비트 동일) |
| 5 | 정책 순전파 | Python 정확 복제 = JS `JSPolicy` 비트 동일 · float32 행렬곱 오차 ≤ 3.9e−7 |
| 6 | 시간 간격·종료 조건 | 15Hz. L3 적신호(835단계) · L5 이탈(667) · L2 시간 초과(901단계, 60.07초)가 JS와 같은 단계·원인·시각 |
| 7 | 처리 속도 | 연결 동기 루프 1×1 1,525 · 1×8 2,864 스텝/초. JS 단독 단일 환경 4,295 스텝/초 |
| A | 기존 L3 후보 → SB3 MlpPolicy | 출력 차이 ≤ 2.4e−7 |
| B | LSTM 상태 초기화 | `episode_start=True`면 0 상태로 돌아가 첫 행동을 재현 |
| C | 소규모 학습(2,048스텝씩) | PPO-MLP 3,365 · RecurrentPPO 1,270 스텝/초(업데이트 포함, 8환경). 학습 시드 범위 위반 0 |
| D | 저장 → 재개 | 정책·옵티마이저·`num_timesteps`·RNG(python·numpy·torch·시드 표본기)·마지막 관측·LSTM 상태 저장 후 재개 = 중단 없는 학습과 **비트 동일** |

## 4. 학습 저장·재개 설계 (6단계)

- **체크포인트(N 업데이트마다, 예: 50k 스텝):**
  - `model.save()`: 정책·옵티마이저·`num_timesteps`·하이퍼파라미터·`policy_kwargs`(LSTM 크기 포함).
  - `rng.pkl`: python·numpy·torch RNG, VecEnv 시드 표본기 상태, 사용 시드 목록.
  - `norm.json`: 고정 정규화 파일 경로와 SHA-256 — 학습 중 바뀌지 않음.
  - `meta.json`: 전역 스텝, 실험·팔·시드, 커밋 해시, 사전 등록 해시.
- **재개:**
  - 같은 프로세스 안에서는 마지막 관측·LSTM 상태까지 이어 받아 **비트 동일**하다(검증 D).
  - 프로세스를 다시 시작할 때는 시뮬레이터 내부 상태를 직렬화하지 않는다. 대신 모든 환경을 저장된 시드 표본기 상태로 새 에피소드부터 시작한다. 결정론적이지만, 중단 없는 학습과는 진행 중이던 에피소드만큼 다르다. 보고서에 '재개 경계'로 기록한다.
- **로그:** SB3 `tensorboard_log`(손실·KL·엔트로피·에피소드 보상). 종료 원인 분포는 `episode_log`를 CSV로 남긴다.
- **학습 종료 후 자동 평가:** 같은 연결로 평가 시드(900000~900049, L2·L3·L5, 결정론 μ, LSTM은 에피소드 시작마다 상태 초기화)를 돌려 도로별 종료 원인을 기록한다. 형식은 `scripts/p13/eval-roads.mjs`와 같다.
  - 주의: JS `evalLevel`은 레벨마다 환경 하나를 재사용한다. 연결 평가도 같은 방식을 따라야 한다. 현재 검증은 새 환경 기준(검증 6)이라, 본 실험 전에 재사용 방식 동등성을 확인한다.
- **ONNX·TF.js 변환과 배포:** 후보 모델이 성능 개선을 보인 뒤 별도로 진행한다(이번 범위 아님).

## 5. 재현 방법

```bash
python3 -m venv .venv-oss && .venv-oss/bin/pip install -r python/requirements.txt
.venv-oss/bin/python python/tests/smoke_bridge.py
.venv-oss/bin/python python/tests/smoke_sb3.py
```

(이 세션에서는 가상환경을 저장소 밖 임시 디렉터리에 만들었다. 저장소에는 `requirements.txt`만 둔다.)
