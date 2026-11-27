# 오픈소스 조사 · 현재 시스템 검증 · 도입 계획 (2026-11-27)

표기: ✅ = 이 컨테이너(Linux, Node 22, Python 3.13)에서 실제로 실행·측정한 항목 · 📄 = 저장소 코드/문서를 읽어 확인한 항목(실행 안 함) · ⬜ = 확인하지 못한 항목

조사 대상은 각 저장소의 최신 기본 브랜치를 `git clone --depth 1`로 받아 코드를 직접 읽었습니다. 코드 복사는 하지 않았고, 이 프로젝트에 맞게 다시 구현한 것은 아이디어 수준입니다.

---

## 0. 현재 아키텍처 요약 (소스 약 8,900줄)

| 층 | 파일 | 역할 |
|---|---|---|
| 월드 | `src/world/*` | 2루프 도시 도로망(교차로 4·회전 경로), 운동학 자전거 모델 + 마찰 한계, 신호등, 보행자, NPC |
| 에이전트 | `src/agents/*` | 전문가(IDM + 순수 추종, 특권 정보), 내비, DART 복귀 |
| 센서 | `src/sensors/sensorSuite.js`, `src/rl/markings.js` | LiDAR·Radar·GNSS/IMU·카메라(렌더), 노면 반사율·신호 조도 |
| 학습 엔진 3종 | `src/ml/*`(BC·DAgger·자동 성장 루프, 브라우저) · `src/ai/evo*`(OpenAI-ES) · `src/rl/*`(V3 BC→PPO, Node + 브라우저 관전) |
| UI | `src/sim/lab.js`, `src/ui/*`, `src/render/sceneView.js` | Three.js 3D, 대시보드 |
| 실행 | `scripts/*.mjs` | Node 학습기 (`npm run train:ppo`, `train:ppo:l3`), A/B·표현 실험 |

## 1. 기존 기능 실제 동작 검증

| 항목 | 방법 | 결과 |
|---|---|---|
| ✅ V3 PPO가 정책을 갱신하는가 | `tests/verify-learning.mjs`: 약한 BC(전문가 2,000스텝·2 epoch)에서 출발, PPO 20회 | 가중치 상대변화 6.5% · 탐침 행동 변화 \|Δμ\| 0.041 · **미학습 코스 30개 완주 0/30 → 24/30** |
| ✅ V3 DAgger가 정책을 갱신하는가 | 같은 출발점, DAgger 3라운드(β 0.5→0) | 가중치 상대변화 14.7% · **0/30 → 22/30** · 차선 오차 38.4 → 13.7cm |
| ✅ 평가가 결정론적인가(대조군) | 업데이트 0회로 같은 가중치 재평가 | 결과 완전 일치 |
| ✅ 평가 도로가 학습 도로와 다른가 | 코스 기하 해시: 평가 30개 vs 학습 표본 300개 | 겹침 0 |
| ✅ 기존 BC 엔진 자동 성장 루프(브라우저) | `tests/verify-bc-loop.cjs` 축소 설정(수집 800 · 2 epoch · DAgger 20초) | 초기 BC 후 가중치 합 4.12→25.44, DAgger 151프레임 추가 후 재학습 23.84→29.99 (모델 v1→v2). 벤치 30초 주행 9.9→56→95m. **단, 벤치는 고정 시드 1개 · 학습과 같은 도시 → 독립 평가가 아님** |
| ✅ 센서 모델 | `tests/rl-unit.mjs` (19항목) | 결정론, 반사율 범위, 신호 조도 적·녹 구분, GAE 참조 일치, JS/TF 순전파 일치, 텐서 누수 없음, 비대칭 Critic 분리, 학습 재현성 |
| ✅ 전문가 기준선 | L3 · 변형 도시 L5 각 50시드 | 50/50 · 50/50 |

## 2. 현재 시스템의 기술적 문제점 (검증 중 발견)

1. **L3(신호·회전) 성능 한계:** 최선 22%. 보상 변경(MetaDrive식 차선 계수, SB3식 보상 정규화)으로는 개선되지 않음(§7 A/B). 표현력(망 크기·시간 문맥)이 병목인지 §7 표현 실험으로 확인.
2. **도시 도로가 1종류뿐:** L3 평가가 학습과 같은 도로에서 이뤄져 '미학습 도로' 일반화를 잴 수 없었음 → 시드별 변형 도시(L5) 추가로 해결 ✅.
3. **BC 엔진 벤치마크가 독립 평가가 아님:** 고정 시드 1개, 학습과 같은 도시.
4. **학습 재현성 없음:** 셔플·초기화가 `Math.random` → 같은 명령도 매번 다른 결과. `seed` 옵션 추가로 해결 ✅(단위 테스트).
5. **`ActorCritic`을 한 프로세스에서 2개 만들면 오류**(TF 변수 이름 `logStd` 중복) → 고유 이름으로 해결 ✅.
6. **채점 일부가 전문가 함수에 의존:** '정체' 판정이 "전문가라면 출발했을까"를 계산(조종에는 미사용). ScenarioRunner처럼 기준(criterion)을 독립 모듈로 분리하는 것이 바람직.
7. **NPC 차선 변경이 확률 기반:** 차량 추종은 IDM이지만 차선 변경 판단 모델(MOBIL 등)이 없어 교통 다양성·현실성이 제한됨.
8. **차량 동역학 단순:** 운동학 자전거 모델 + 횡가속 한계. 타이어 슬립·하중 이동 없음.
9. **테스트 환경 의존:** `tests/` 31개 파일에 Linux 컨테이너 경로(`/tmp/claude-0/...`)가 하드코딩, Playwright가 `devDependencies`에 없음 → Windows에서 그대로 실행 불가.
10. **학습 속도:** Node 단일 스레드 + TF.js `cpu` 백엔드. 환경은 빠르지만(L1 1만·L3 3.5천 결정/초) 업데이트가 2,048표본당 약 3~4초.

## 3. 도입 가치가 높은 오픈소스 TOP 5

| 순위 | 프로젝트 | 라이선스 | 왜 |
|---|---|---|---|
| 1 | **MetaDrive** | Apache-2.0 | 절차적 지도 생성(BIG 알고리즘 + 블록)으로 학습/평가 지도를 분리하는 구조 — 미학습 도로 일반화 평가의 표준. 보상 설계(차선 계수) |
| 2 | **openpilot** | MIT | 시간 문맥(과거 특징 버퍼)·의도(desire) 입력·조향/가속 부드럽게 하기(`smooth_value`, 횡저크 제한 `clip_curvature`) — L3 병목에 직접 관련 |
| 3 | **Stable-Baselines3** (+ sb3-contrib) | MIT | 검증된 PPO 세부(가치 클리핑, 엔트로피, 보상 정규화, 직교 초기화), RecurrentPPO(LSTM) |
| 4 | **CARLA ScenarioRunner** | MIT | 평가 기준을 원자 단위 클래스로 분리(`CollisionTest`, `RunningRedLightTest`, `OutsideRouteLanesTest`, `RouteCompletionTest`…) + 표준 시나리오 목록 |
| 5 | **HighwayEnv** | MIT | IDM/MOBIL 교통 모델(`IDMVehicle.mobil`), 관측 유형(TTC·점유 격자), 가벼운 벤치마크 |

차순위: imitation(DAgger β 스케줄·BC 엔트로피 정규화 — 이미 같은 구조를 구현), Scenic(확률적 시나리오 DSL), TransFuser(GRU 경유점 디코더 — 원칙 검토 필요), SUMO(대규모 교통 — 브라우저와 직접 연동 불가), Jolt(타이어 모델 — 현재 단계에선 과함).

## 4. 프로젝트별 참고 코드·알고리즘 (📄 파일 위치는 조사 시점 기본 브랜치)

- **MetaDrive** `metadrive/component/algorithm/BIG.py`(블록을 확률적으로 이어 붙이는 지도 생성, `PGBlockDistConfig`), `component/pgblock/*`(직선·곡선·교차로·T자·회전교차로·램프…), `envs/metadrive_env.py`의 `reward_function`: `driving_reward × Δ종방향 × lateral_factor + speed_reward`, 실패별 페널티, `start_seed`/`num_scenarios`로 학습·평가 지도 분리.
  - 적용 ✅: `cityVariant(seed)` — 기존 2루프 도로망 파라미터(폭·높이·코너 반경·S자)를 시드로 바꿔 미학습 도시 생성(교차로 4개 구조 유지, 기본 도시는 그대로). 평가 레벨 L5.
  - 적용 ✅(실험): `DrivingEnv({ reward: 'lateral' })` — 진행 × clip(1 − 2\|횡오차\|/차선폭). 결과는 §7.
- **openpilot** `selfdrive/modeld/constants.py`(`DESIRE_LEN = 8`, 과거 특징 버퍼), `modeld.py`(이전 출력·desire 펄스를 다음 입력으로), `controls/lib/drive_helpers.py`(`smooth_value`, `clip_curvature`: 최대 횡저크 5 m/s³), `desire_helper.py`(차선 변경 상태 기계).
  - 적용 후보: 1·2초 전 프레임을 관측에 추가(실험 §7), 정책 출력 저역통과/저크 제한(행동 후처리 — 운전 규칙이 아니라 액추에이터 제약으로 볼 수 있으나 원칙 확인 필요).
- **Stable-Baselines3** `ppo/ppo.py`(`clip_range_vf`, `ent_coef`, `target_kl`, `max_grad_norm`), `common/vec_env/vec_normalize.py`(`ret_rms`로 보상 나누기), `common/policies.py`(`ortho_init`: 은닉 √2, 정책 0.01, 가치 1). sb3-contrib `RecurrentPPO`.
  - 이미 있음: 클리핑, GAE, 이점 정규화, 기울기 노름 클리핑, KL 조기 종료.
  - 적용 ✅(실험): 보상 정규화 + `entCoef` 옵션(`ActorCritic.update`). 결과는 §7.
- **CARLA ScenarioRunner** `srunner/scenariomanager/scenarioatomics/atomic_criteria.py`(기준 22종, 각각 상태·실패 시점·값을 기록), `srunner/scenarios/`(`signalized_junction_left_turn`, `cut_in_with_static_vehicle`, `follow_leading_vehicle` 등).
  - 적용 후보: `env._advance`에 흩어진 판정을 `criteria.js`(충돌·도로 이탈·역주행·적색·차선·정체·회전)로 분리하고 에피소드마다 기준별 결과를 기록.
- **HighwayEnv** `vehicle/behavior.py`: `IDMVehicle.acceleration`(COMFORT_ACC_MAX 3, TIME_WANTED 1.5, DELTA 4), `mobil()`(새 후행차 감속 안전 조건 + 이득 > `LANE_CHANGE_MIN_ACC_GAIN` 0.2), `envs/common/observation.py`(`TimeToCollisionObservation`, `OccupancyGridObservation`).
  - 적용 후보: NPC 차선 변경을 MOBIL 판단으로(교통 다양성). 전문가는 이미 IDM 사용.
- **imitation** `algorithms/dagger.py`(`LinearBetaSchedule`, `ExponentialBetaSchedule`, `InteractiveTrajectoryCollector`, `extend_and_update`), `algorithms/bc.py`(손실 = 음의 로그우도 − 엔트로피 가중 + L2).
  - 이미 같은 구조: V3 DAgger(β 0.5→0 선형, 데이터 누적, 이어서 학습).
- **Scenic** `src/scenic/domains/driving/behaviors.scenic`(`FollowLaneBehavior`, `LaneChangeBehavior`…), 예제의 `require (distance to parkedCar) > 20` — 제약을 만족하는 시나리오를 확률적으로 샘플링.
  - 적용 후보: `stageEvents`를 "파라미터 분포 + 제약" 형태로 바꿔 시나리오 다양화.
- **TransFuser** `team_code_transfuser/model.py`: `GRUCell` 경유점 디코더(`pred_len` 4) + `PIDController`(turn/speed). 
  - 주의: 경유점 → PID 변환은 손으로 쓴 제어기라 "AI 추론 코드에 운전 규칙 금지" 원칙과 충돌할 수 있음. 도입 시 승인 필요.
- **SUMO** `src/microsim/cfmodels/MSCFModel_IDM.cpp`, `lcmodels/MSLCM_LC2013.cpp`. TraCI(TCP) 연동이 필요해 브라우저/Pages와 직접 결합 불가.
- **Jolt Physics** `Jolt/Physics/Vehicle/WheeledVehicleController.h`(슬립비·슬립각 마찰 곡선, 엔진·변속기). WASM 포팅(JoltPhysics.js)이 있으나 현재 운동학 모델 대비 이득보다 비용이 큼.

## 5. 호환성 · 도입 난이도

| 프로젝트 | 현재 구조(브라우저·TF.js·정적 Pages)와의 관계 | 난이도 |
|---|---|---|
| MetaDrive | Python + Panda3D. 코드 결합 불가 → **알고리즘만 JS로 이식**(이미 변형 도시 1단계 완료) | 중 |
| openpilot | 코드 결합 불가(실차용). 아이디어(시간 문맥·저크 제한)만 이식 | 하~중 |
| SB3 | Python/PyTorch. JS PPO에 세부 기법만 이식(완료: 엔트로피·보상 정규화 옵션). Python 학습기를 쓰려면 별도 로컬/서버 + 모델 변환(ONNX→TF.js) 필요 | 하(이식) / 상(병행 운용) |
| ScenarioRunner | CARLA 전용. 기준 클래스 설계만 이식 | 하 |
| HighwayEnv | Python. MOBIL 공식만 JS로 | 하 |
| imitation | 이미 같은 알고리즘 보유 | – |
| Scenic | 자체 언어 + Python. 개념만 | 중 |
| TransFuser | PyTorch·카메라+LiDAR·GPU. 원칙 검토 필요 | 상 |
| SUMO | 외부 프로세스 + TraCI. 정적 Pages 불가 | 상 |
| Jolt | WASM 가능하나 동역학 전면 교체 | 상 |

**GitHub Pages 제약:** 정적 호스팅이라 Python 학습은 Pages에서 돌 수 없습니다. 현재 구조처럼 **학습은 로컬 Node(또는 로컬 Python) → 결과 JSON만 `public/models/`에 커밋 → Pages는 추론·관전만**이 맞습니다. Python 학습기를 추가한다면 PyTorch 모델을 TF.js로 변환하는 단계(ONNX → tfjs-converter 등)가 필요합니다.

## 6. GPU · CPU 요구사항

| 대상 | 측정/근거 | 요구 |
|---|---|---|
| 이 프로젝트 V3 학습 ✅ | 4코어 컨테이너: L1 1만·L3 3.5천 결정/초, PPO 업데이트 2,048표본 약 3~4초, L3 학습 1회 15~25분 | CPU만, RAM 1~2GB |
| 이 프로젝트 브라우저 관전 ✅ | iPhone 15 Pro 에뮬레이션·데스크톱 Chromium(소프트웨어 GL) 동작 | 일반 노트북·휴대폰 |
| HighwayEnv ✅ | `highway-fast-v0` 약 60스텝/초 (다른 학습 3개와 CPU 공유 중) | CPU |
| SB3 ✅ | CartPole PPO 4,096스텝 학습·평가 동작(가중치 변화·평가 보상 400). PyPI torch는 CUDA 빌드라 venv 5.9GB | MLP는 CPU, CNN은 GPU 권장 |
| imitation ✅ 설치 | 설치 시 SB3 2.2.1·gymnasium 0.29.1로 낮춤 → HighwayEnv 1.12(gymnasium ≥1.0 선언)와 **의존성 충돌 경고**. `highway-fast-v0`는 실행됨 | CPU |
| MetaDrive ⬜ | 미설치(📄 문서: CPU 동작, 렌더링 시 GPU 권장) | CPU / 카메라 렌더 시 GPU |
| CARLA + ScenarioRunner ⬜ | 📄 CARLA 공식 권장: GPU VRAM 6GB 이상(8GB 권장), 디스크 수십 GB | GPU 필수 |
| TransFuser ⬜ | 📄 CUDA 학습·추론 | GPU 필수 |
| SUMO, Scenic, Jolt ⬜ | 📄 CPU | CPU |
| openpilot ⬜ | 📄 Ubuntu 대상, Windows는 WSL2 | – |

**Windows:** 이 컨테이너는 Linux라 **Windows에서 실제 설치·실행은 확인하지 못했습니다(⬜).** 확인된 사실과 위험은 다음과 같습니다.
- 앱·학습기: 의존성이 순수 JS(three, @tensorflow/tfjs, vite)라 `npm install` → `npm run dev` / `npm run train:ppo`는 OS 독립적으로 동작할 것으로 예상(네이티브 애드온 없음, 스크립트는 `node` 직접 호출).
- 테스트: 31개 파일의 Linux 경로 하드코딩, Playwright 미선언 → Windows에서는 수정 없이 실행 불가.
- Python 쪽: SB3·imitation·HighwayEnv·Scenic은 Windows pip 설치 지원(📄). CARLA는 Windows 패키지 제공(📄), openpilot은 WSL2 필요(📄), SUMO는 Windows 설치 파일 제공(📄).

## 7. 실험 (같은 시드 · 같은 조건 비교)

### 7-1. A/B: 보상·PPO 세부 (출발 = L3 후보, PPO 60회, 마지막 정책, 블라인드 50시드)
환경 시드·행동 표본 난수·Critic 초기화 동일. 체크포인트 선택 없음(선택 편향 제거).

| 변형 | L3 학습 도시 | L5 미학습 도시 | L1 | L2 | L1 차선 오차 |
|---|---|---|---|---|---|
| 출발점(추가 학습 없음) | 11/50 | 10/50 | 50/50 | 46/50 | – |
| base (현재 보상) | 10/50 | 13/50 | 50/50 | 45/50 | 16.5cm |
| MetaDrive 차선 계수 보상 | 11/50 | 9/50 | 50/50 | 48/50 | 12.4cm |
| SB3 보상 정규화 + 엔트로피 0.003 | 4/50 | 5/50 | 50/50 | 47/50 | 11.4cm |

판정: 50시드 표준오차 약 ±3. **어느 변형도 L3를 의미 있게 개선하지 못함.** SB3 변형은 L3에서 오히려 악화(4 vs 10). 차선 계수 보상은 L1 차선 오차를 줄이는 경향(12.4 vs 16.5cm)만 보임. 시드 1개 결과라 확정 아님.

### 7-2. 표현력 실험 (같은 데이터 시드 · BC 4만 + DAgger 3라운드 × 3만)
데이터 수집 시드·BC 초기화 seed 동일, PPO 없음(BC + DAgger만), 블라인드 50시드. 팔마다 학습 시드 1개.

| 팔 | 파라미터 | 최종 학습 MSE | L3 학습 도시 | L5 미학습 도시 | 합계 /100 |
|---|---|---|---|---|---|
| 은닉 64 · 0.2초 문맥(현재) | 1.3만 | 0.0109 | 1/50 | 0/50 | 1 |
| 은닉 64 · + 1초·2초 전 프레임 | 1.9만 | 0.0096 | 3/50 | 3/50 | 6 |
| **은닉 256 · 0.2초 문맥** | 10.1만 | 0.0067 | **7/50** | **11/50** | **18** |
| 은닉 256 · + 1초·2초 전 프레임 | 12.4만 | 0.0039 | 9/50 | 5/50 | 14 |

판정:
- **망 크기는 효과가 뚜렷함:** 64 → 256에서 합계 1 → 18(시간 문맥 없음), 6 → 14(있음). 학습 오차도 0.0109 → 0.0067. PPO 없이 BC + DAgger만으로 기존 L3 후보(11/50, PPO 포함)에 근접.
- **시간 문맥(1·2초 전 프레임)은 혼재:** 학습 오차는 확실히 낮아지지만(0.0067 → 0.0039) 블라인드 성적은 L3 +2, L5 −6. 미학습 도시에서 나빠져 결론 보류(시드 반복 필요).
- 학습 시간: 은닉 256은 64보다 약 5~6배 느림(BC + DAgger 약 23~27분 vs 4~5분, CPU 4코어를 4개 실험이 공유).
- 결론: §7-1에서 보상을 바꿔도 안 되던 L3 병목의 주원인은 **표현력(망 크기)** 쪽이라는 근거. 다음 단계는 은닉 256 BC + DAgger 위에 PPO를 올리고 학습 시드 3개로 반복.

### 7-3. 다음 실험 설계 (모든 개선에 공통)
1. **비교 단위:** 같은 출발 가중치·같은 `seed`(초기화·셔플·환경·표본)·같은 업데이트 예산. 변경점은 1개.
2. **반복:** 변형마다 학습 시드 3개 이상. 평균과 범위 보고.
3. **평가:** 마지막 정책(또는 검증 시드로만 고른 체크포인트), 블라인드 시드 900000~900049, 교관·전문가 OFF, 결정론 μ.
4. **일반화:** 학습 도시(L3)와 미학습 변형 도시(L5)를 항상 함께 보고. 코스는 시드마다 새 도로(겹침 0 확인).
5. **지표:** 완주율, 신호 위반율(적색 / 신호 교차로 통과), 회전 위반율, 충돌률, 차선 오차, 평균 주행, L1·L2 유지(퇴보 ≤ 2시드).
6. **유의성:** 50시드 이항 표준오차 약 ±3 에피소드. 차이가 6 미만이면 "차이 없음"으로 보고하고 시드를 늘림.
7. **학습 갱신 확인:** 가중치 상대변화와 고정 탐침 관측의 행동 변화, 업데이트 0회 대조군.

## 8. 개선 우선순위

| 순위 | 작업 | 근거 | 상태 |
|---|---|---|---|
| 1 | 미학습 도로 평가(변형 도시 L5) | 일반화 측정 불가 문제 | ✅ 완료(전문가 50/50, 기본 도시 불변 확인) |
| 2 | 학습 재현성(seed)·ActorCritic 다중 생성 | 공정한 A/B의 전제 | ✅ 완료(단위 테스트) |
| 3 | 학습 갱신 검증 스크립트 | PPO·DAgger 실제 갱신 증명 | ✅ 완료 |
| 4 | 은닉 256 정책 + DAgger + PPO (시드 3개 반복) | §7-2: 망 크기가 L3 병목 | 근거 확보 ✅ · 학습·승격은 ⬜ 미착수 |
| 5 | 평가 기준 모듈 분리(ScenarioRunner식) + BC 엔진 벤치 다시드화 | 독립 평가 | ⬜ 미착수 |
| 6 | 테스트 이식성(경로·Playwright 선언) | Windows | ⬜ 미착수 |
| 7 | NPC MOBIL 차선 변경 | 교통 현실성 | ⬜ 미착수 |
| 8 | 변형 도시의 3D 렌더링(현재 Node 평가 전용) | 관전 | ⬜ 미착수 |
| 보류 | SUMO·CARLA·TransFuser·Jolt | 정적 Pages·GPU·원칙 | – |
