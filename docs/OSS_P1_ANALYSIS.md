# P1. 현재 코드 구조 · 4개 오픈소스 상세 분석 (2026-11-28)

조사 방법: 각 저장소를 기본 브랜치에서 `git clone --depth 1`로 받아 소스·테스트를 직접 읽음. 코드 복사는 하지 않음(아래 "적용 방식" 참고).

## 1. 현재 코드 (파일:줄 기준)

| 항목 | 위치 | 현재 동작 |
|---|---|---|
| 센서 생성 | `src/sensors/sensorSuite.js:38` `SensorSuite(opts.rng)` | 인스턴스별 RNG(결정론). LiDAR·Radar·GNSS/IMU·카메라(BC 엔진용 렌더) |
| LiDAR Raycast | `sensorSuite.js:54` `lidar()` | 28빔 270°, 정적 선분(`staticSegmentsNear`)·차량 OBB·보행자 원과 교차 → 최솟값 × (1 + N(0, noise)) → 최대 40m 클램프. **반환은 거리·방향뿐(맞은 물체 종류·노이즈·측정 실패 여부 미기록)** |
| 반사율 | `src/rl/markings.js:30` `reflectanceAt()` | 가장 가까운 경로에 투영한 (s, d)로 노면 종류 판정: 아스팔트 0.15 · 흰선 0.9 · 노란선 0.85 · 연석 0.35 · 횡단보도 줄무늬 · 정지선. 관측은 `obs.js:31~41` 근거리 6m·원거리 15m 행, 칸마다 6점 평균 × 도로 이득 + N(0, 0.03) |
| Camera | `sensorSuite.js:150~160`, `src/render/sceneView.js` | 오프스크린 렌더(64×64 광각 + 망원). **V3 PPO 정책 입력에는 없음**(BC·진화 엔진만 사용) |
| AI 관측 벡터 | `src/rl/obs.js:23` `frame()` · `:65` `push()` | 45차원 × 3프레임 = 135: LiDAR 12구역 최솟값/40, 반사율 16, 신호 조도 RGB 3, Radar 2×3, 자차 4, 내비 4 |
| 정규화 | `obs.js:74` `ObsNorm` | BC 데이터로 평균·표준편차(Welford) 고정 → ±5 클램프 |
| Actor-Critic | `src/rl/ppo.js:67` | Actor 135→H→H→2(tanh), 상태 무관 logσ, Critic 135(+특권 9)→H→H→1. 추론은 순수 JS `JSPolicy`(`:14`) |
| PPO 업데이트 | `ppo.js:123` `update()` | 클리핑 대리손실, KL 앵커(`klBeta`), 교관 BC 보조(`bcBeta`), 엔트로피(`entCoef`), 기울기 노름 클리핑, 근사 KL 조기 종료 |
| DAgger 수집 | `scripts/exp-h256.mjs` `collect()`, `scripts/train-ppo-l3.mjs` | 정책(확률 β로 전문가) 주행 + 매 스텝 전문가 레이블, 데이터 누적. **실패 위치·시나리오 ID·중복 여부 미기록** |
| 모델 저장·챔피언 교체 | `scripts/train-ppo.mjs:193`, `train-ppo-l3.mjs:209`, `ppo.js:179` `exportActor()` | `public/models/ppo-champion.json`(Actor + ObsNorm + 지표). L3 학습기는 통과 기준 미달이면 후보 파일로만 저장. 백업 `public/models/archive/` |
| 도로 생성 | `src/world/roadNetwork.js:153`(도시 2루프, `opts`로 변형), `src/ai/scenarios.js:152` 코스(시드별), `:216` `cityVariant()` | 도시는 교차로 4개 고정 위상, 코스는 시드별 폐곡선 |
| 시나리오 관리 | `scenarios.js:231` `makeStageWorld()` + `stageEvents` | 단계별 코드 상수. **JSON 시나리오·ID·난이도 파라미터 없음** |
| 평가·로그 | `scripts/lib/evalSuite.mjs:10` | 블라인드 50시드, 완주·충돌·이탈·신호·회전·속도·도달·차선 오차. 결과 JSON 보존(`experiments/`) |

## 2. 오픈소스 상세

### A. Simple Scenario (MIT, ika RWTH Aachen) — 분석 + 형식·알고리즘 재구현
- 확인한 파일: `simple_scenario/scenario.py`(1,407줄), `vehicle.py`(990줄), `road/synthetic_road.py`·`straight_segment.py`·`arc_segment.py`·`clothoid_segment.py`, `demo/examples/example_scenario{1..4}.json`, `test/test_vehicle.py`(차선 변경 다항식 테스트).
- 데이터 구조: `{scenario_id, road:{n_lanes, lane_width, segments[], speed_limit, goal_position}, ego_configuration:{start_lanelet_id, start_s, v0}, vehicles:[{vehicle_id, start_lanelet_id, start_s, start_t, v0, a0, a_delay, a_profile:'constant', lc_direction, lc_delay, lc_duration}], duration, dt}`.
- 알고리즘: 주변 차량은 **개루프(미리 계산된) 궤적**. 가속은 `a_delay` 뒤 일정 `a0`(`_get_full_acceleration_vector`, vehicle.py:839), 차선 변경은 **5차 다항식 횡변위**(시작·끝 횡속도·횡가속 0, vehicle.py:849~912).
- 제3자: `third_party_licenses/commonroad-io-LICENSE.txt`(BSD-3) — 우리는 commonroad를 쓰지 않음.

### B. Scenario Generator (Apache-2.0, ika RWTH Aachen) — 데이터 형식 호환만
- 확인한 파일: `scenario_generator/io/scenario_files.py`(`write_trajectory_json`, `load_trajectory_json`, `load_trajectory_json_dimensions`), `scenario_elements/road_user/trajectory.py`(`as_moving_series`), `webapp/server.py:990`(`trajectory_payload`), `io/import_validation.py` + `config/default_config.yml`(가져오기 제한), `LICENSE-3rdparty`.
- Trajectories JSON: `{ "<배우 이름>": { time_s[], x_m[], y_m[], speed_mps[], yaw_rad[], z_m[]?, detected[]?, actor_type, coordinate_reference:"bounding_box_center", dimensions:{length_m, width_m, height_m, actor_type, …} } }`.
- 좌표: OpenDRIVE 관례(x 동쪽, y 북쪽, yaw는 +x에서 반시계). 제한: 배우 256, 배우당 웨이포인트 100,000, 좌표 |x| ≤ 1e7m.
- NOTICE 파일 없음(Apache-2.0 §4(d) 의무 대상 없음). 코드를 가져오지 않고 형식만 읽으므로 LICENSE 동봉 의무도 발생하지 않음.

### C. LISA (라이선스 **미확인**) — 개념만 참고, 코드 미사용
- README에 "license-MIT" 배지만 있고 **LICENSE 파일이 없음** → 이용 허락으로 볼 수 없어 코드 복사·포함 금지.
- 확인한 구조(개념): `apps/simulator/src/sensors/types.ts`의 측정값 `{detected, measRange|null, snr, amp}`(측정 실패를 null로 명시), `sim/pipeline.ts`의 `Frame`이 **truth 필드(렌더·지표 전용) / sensor+perception 필드 / decision** 으로 나뉘어 매 틱 기록, 결정은 측정값만 사용. 테스트 `pipeline.test.ts`: 고정 시드 결정론.
- 독립 구현 계획: 우리 `SensorSuite.lidar(trace)`에 빔별 실제 거리·측정 거리·노이즈·맞은 물체 종류·실패 여부를 기록하는 추적(trace) 레코드, 정답 누출 검사.

### D. RLiable (Apache-2.0, google-research, 보관 처리) — 공식 재구현 + 오프라인 교차 검증
- 확인한 파일: `rliable/metrics.py`(`aggregate_iqm` = `scipy.stats.trim_mean(…, 0.25)`, `probability_of_improvement` = Mann-Whitney U / (n·m), 태스크 평균), `rliable/library.py`(`get_interval_estimates`, `StratifiedBootstrap`: 태스크별로 런을 독립 재표본, `create_performance_profile`: τ 초과 비율).
- 런타임 의존성으로 넣지 않음. JS로 같은 정의를 구현하고, 개발용 Python 환경의 rliable 결과와 같은 입력에서 비교.

## 3. 도입 표

| 오픈소스 | 가져올 기능 | 기존 구현 위치 | 신규 구현 위치 | 기대 효과 |
|---|---|---|---|---|
| Simple Scenario | JSON 시나리오(ID·시드·파라미터), 개루프 주변 차량(지연 후 일정 감속), 5차 다항식 차선 변경(Cut-in) | `scenarios.js` `makeStageWorld`·`stageEvents` | `src/scenarios/spec.js`, `generator.js`, `scripted.js` | 위험 상황을 재현 가능하게 자동 생성 → 취약 상황 집중 학습·평가 |
| Scenario Generator | Trajectories JSON 가져오기(시간·위치·속도·yaw·크기·감지 여부), 제한값 검증 | 없음 | `src/scenarios/importTrajectories.js` | 외부 도구로 만든 상황을 코드 수정 없이 재생·평가 |
| LISA (개념만) | 정답/측정 분리 기록, 측정 실패 명시, 정답 누출 검사 | `sensorSuite.js` `lidar()`, `obs.js` `frame()` | `src/sensors/trace.js`, `tests/sensor-trace.mjs` | 센서 오류 원인 진단(횡단보도 착시 가설 검증) |
| RLiable | IQM, 층화 부트스트랩 CI, 개선 확률, 성능 프로필 | `scripts/agg-h256.mjs`(평균·표준편차·최악만) | `scripts/lib/rlstats.mjs`, `tests/rlstats-vs-rliable.py` | 소수 시드에서도 신뢰 구간 기반 챔피언 판정 |
