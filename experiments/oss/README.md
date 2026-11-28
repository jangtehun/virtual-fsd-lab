# 오픈소스 기반 고도화 실험 기록 (P0 ~ P8)

## P0. 백업 · 기준선 (2026-11-28)
- 코드 백업: 브랜치 `backup/pre-oss-upgrade` (= a3e61c4), 원격에도 푸시
- 모델 백업: `public/models/archive/` (+ `SHA256SUMS`). 복구: `cp public/models/archive/ppo-champion-b05e766.json public/models/ppo-champion.json`
- 기준선 재측정: `P0-baseline.json` (scripts/eval-suite.mjs, 블라인드 50시드 900000~, 결정론) — h256 실험 때 측정과 바이트 단위 동일

| 모델 | L1 | L2 | L3 | L5 | L1 차선 오차 | L3 충돌 | L3 신호 위반율 |
|---|---|---|---|---|---|---|---|
| 챔피언 (b05e766) | 100% | 92% | 0% | 4% | 8.1cm | 8% | 30.5% |
| L3 후보 (9c56592) | 100% | 92% | 22% | 20% | 8.1cm | 20% | 7.1% |

요청서의 기준(L2 92% · L3 22% · 차선 8cm)은 **L3 후보**의 값입니다. 공식 챔피언의 L3는 0%입니다. 이후 비교는 두 모델 모두와 합니다.

## P1. 코드·라이선스 분석
- 문서: `docs/OSS_P1_ANALYSIS.md` (현재 코드 위치표 · 4개 저장소의 실제 파일/함수 · 도입 표)
- 라이선스: Simple Scenario MIT(+ commonroad BSD-3 고지) · Scenario Generator Apache-2.0(NOTICE 없음, LICENSE-3rdparty) · RLiable Apache-2.0(보관) · **LISA: LICENSE 파일 없음 → 코드 사용 금지, 개념만**
- 코드 복사 없음. 이후 단계의 구현은 모두 독립 작성(형식·수식·알고리즘 재구현)

## P2. 센서 파이프라인 (LISA의 Truth vs Perception 개념 — 코드 미사용, 독립 구현)
변경 파일: `src/sensors/sensorSuite.js`(LiDAR trace), `src/rl/obs.js`(trace·reflMode), `src/rl/markings.js`(진단 모드), `src/rl/env.js`(옵션 전달), `src/rl/ppoWatch.js`·`src/ui/ppoPanel.js`·`index.html`(디버그 패널), `tests/sensor-trace.mjs`, `tests/sensor-debug.cjs`, `scripts/sensor-ablation.mjs`

- 정답 분리 검사 ✅ `tests/sensor-trace.mjs` 9/9: 계획 차선·기준 오프셋·회전 계획(정답)만 바꿨을 때 관측 불변(30회, 누출 0), obs.js 정적 검사, 빔 16,800개 측정 = 실제 + 노이즈, 상대 노이즈 σ 0.0050(설정 0.005), 맞은 물체 종류(정적·차량·보행자·빈 공간 8.3%) 기록, 반사율 16칸 정답/측정/노이즈
- 기본 동작 불변 ✅ L3 후보 전체 평가가 변경 전과 바이트 단위 동일, 전문가 L3·L5 50/50
- 디버그 패널 ✅ PPO 탭 '센서 디버그': LiDAR 실제/측정 거리·물체 종류, 반사율 측정/정답, 정답 차선 오차(디버그 전용), 조향, 관측 오차. 브라우저 테스트 오류 없음

### 횡단보도 착시 통제 실험 (`P2-crosswalk-ablation.json`, 모델 고정, 블라인드 50시드 × L3·L5, Fisher 정확 검정 A 대비)
| 모델 · 레벨 | A 기존 | B 횡단보도·정지선 제거 | C 거리 전용 | D 정답 차선 페인트 |
|---|---|---|---|---|
| L3 후보 · L3 완주 / 접근 이탈 / 신호 위반 | 11 / 1 / 6 | 10 / 0 / **12** | **3** (p=0.04) / **16** (p<0.001) / 4 | 6 / 0 / **16** |
| L3 후보 · L5 | 10 / 1 / 3 | 9 / 1 / 10 | **1** (p=0.008) / **10** (p=0.008) / 8 | 8 / 1 / 18 |
| h256 seed2 · L3 | 10 / 8 / 4 | **1** (p=0.008) / 10 / **19** | **1** (p=0.008) / 17 (p=0.06) / 4 | 5 / 3 (p=0.20) / **22** |
| 챔피언 · L3 | 0 / 1 / 25 | 1 / 0 / 26 | 0 / 11 (p=0.004) / 13 | 0 / 0 / 30 |

결론:
1. **횡단보도 착시 가설은 입증되지 않음.** 가설이 나온 h256 모델에서 횡단보도 페인트를 지워도(B) 교차로 접근 이탈이 줄지 않음(8 → 10). 정답 차선(D)도 8 → 3으로 유의하지 않음(p = 0.20).
2. **반사율 입력은 필수:** 거리 전용(C)이면 모든 모델에서 교차로 접근 이탈이 크게 증가.
3. **새 발견: 횡단보도·정지선 페인트가 적신호 정지 단서로 쓰임.** 지우면(B·D) 신호 위반이 2~5배 증가.
4. 따라서 **어떤 센서 필터·모드도 기본값으로 적용하지 않음**(진단 옵션으로만 남김). 롤백 불필요.

## P3. 시나리오 생성기 (Simple Scenario의 JSON 구조·차량 프로파일 수식 독립 구현)
변경 파일: `src/scenarios/generator.js`(신규), `src/scenarios/curriculum.js`(신규), `src/rl/env.js`(`resetScenario`, 공통 `_begin` 분리), `src/rl/obs.js`(반사율 노이즈 파라미터), `src/agents/navigator.js`(`newTrip({turn})`), `src/world/world.js`(`scripted` 차량은 NPC 차선 계획 제외), `scripts/scenario-bench.mjs`, `tests/scenarios.mjs`, `tests/curriculum.mjs`

- 12개 유형: lane_keep · curve · green_intersection · red_stop · left_turn · right_turn · crosswalk · lead_hard_brake · cut_in · ped_dart · narrow_road · sensor_noise. 난이도 0~1 보간 + 시드 지터
- Simple Scenario에서 가져온 것(수식만, 코드 미복사): 지연 후 일정 가속 프로파일(a_delay, a0), 끝점 횡속도·횡가속 0인 5차 다항식 차선 변경
- 지원 파라미터: 차선 수(1·2), 곡률(최소 반경), 신호 상태(도착 시점 녹/적), 정지선·횡단보도 거리, 주변 차량 수·속도·간격·감속, 보행자 트리거 거리·속도, 센서 노이즈(LiDAR·반사율·도로 이득), 회전 방향, 변형 도시 시드. **미지원(명세에 넣으면 오류): 차선 폭(전역 3.5m), 교차로 각도(90°)**
- 테스트 ✅ `tests/scenarios.mjs` 전부 통과: 12개 유형 결정론·JSON 왕복·다른 시드, 유형별 사건 실제 발생(적/녹 신호 12/12, 회전 12/12, 급정거 12/12, 끼어들기 12/12, 보행자 12/12), 전문가 완주(끼어들기 10/12, 나머지 12/12), 난이도 단조성
- 커리큘럼 ✅ `tests/curriculum.mjs`: 실패율 목표 대역(60~80%) 기반 난이도 조정(무조건 상승 안 함), 약한 유형 우선 출제, L1·L2 보존 과제 25%, 결정론
- 기본 동작 불변 ✅ L3 후보 전체 평가 바이트 단위 동일

### 시나리오 벤치마크 기준선 (`P3-scenario-bench-baseline.json`, 유형별 블라인드 10시드, 난이도 0.5)
| 유형 | 전문가 | 챔피언 | L3 후보 |
|---|---|---|---|
| 직선·곡선 | 10·10 | 10·10 | 10·10 |
| 녹색 교차로·적색 정지·횡단보도 | 10·10·10 | 1·0·1 | 8·6·9 |
| 좌회전·우회전 | 10·10 | 5·1 | 5·6 |
| 급정거·끼어들기·보행자 | 8·10·10 | 0·0·0 | **0·1·5** |
| 좁은 도로·센서 노이즈 | 10·10 | 4·2 | **1**·7 |
| 합계 /120 | 118 | 34 | 68 |

## P4. Scenario Generator Trajectories JSON 가져오기 (형식만 구현, 코드 미사용)
변경 파일: `src/scenarios/importTrajectories.js`(신규), `src/scenarios/generator.js`(`imported` 유형·재생 배우·자세 배치), `src/world/world.js`·`src/world/pedestrians.js`(재생 훅), `src/sensors/sensorSuite.js`(`sensorHidden`), `scripts/import-scenario.mjs`, `tests/import-trajectories.mjs`, `tests/fixtures/*`, `THIRD_PARTY.md`

- 데이터 흐름: Trajectories JSON → 형식 검사(원본 제한값) → 좌표 변환(ENU → (x, −y), heading = −yaw) → 정렬 변환(배율·회전·이동) → 지도 검사(차량 점 2% 넘게 도로 밖이면 오류) → 시나리오 명세(재생 궤적 포함) → 시뮬레이션 → 평가
- 테스트 ✅ 19/19: 차량 1대·여러 대·보행자, 위치 오차 0.01cm, 속도, 등장/퇴장 시각, 자차 초기 자세 정렬, detected=false 구간 센서 숨김, 정렬 없으면 '지도 매핑 불가' 오류, 형식·제한 오류, 명세 저장→재불러오기 같은 주행, 내보내기→다시 가져오기 1mm 이내, **scenario.generator 원본 코드가 쓴 파일** 가져오기(yaw 변환 오차 0.01°), L3 후보 주행까지 연결
- 미지원: OpenDRIVE(.xodr) 지도 자체 가져오기 — 외부 궤적은 이 시뮬레이터의 지도 위에 정렬 변환으로만 배치. 지도가 맞지 않으면 오류로 거부

## P7. RLiable 방식 통계 평가 (P5·P6 비교에 쓰기 위해 먼저 구현)
변경 파일: `scripts/lib/rlstats.mjs`(신규), `scripts/rl-eval.mjs`(신규), `scripts/lib/evalSuite.mjs`(에피소드별 결과 `outcomes`), `tests/rlstats.mjs`, `tests/rlstats_reference.py`(개발 PC 전용), `tests/fixtures/rlstats-*.json`

- 지표: IQM, 평균, 중앙값(rliable 정의: 태스크별 런 평균의 평균·중앙값), 표준편차, 최악, 층화 부트스트랩 95% CI, 개선 확률(Mann–Whitney U/(n·m), CI 포함), 성능 프로필
- 교차 검증 ✅ `tests/rlstats.mjs` 6/6: 같은 입력에서 rliable 1.2.0(Python)과 IQM·평균·중앙값·개선 확률·성능 프로필 **정확히 일치**, 부트스트랩 CI는 허용 오차 내 일치
- 처음 구현에서 중앙값 정의가 달랐음(전체 점수의 중앙값) → rliable 소스(`metrics.aggregate_median`)대로 수정 후 통과
- 환경 문제: 보관 처리된 rliable은 최신 pandas 3과 `arch` 호환성 문제로 import 실패 → 개발 환경에서만 `pandas<3`으로 고정. 런타임(브라우저·Pages)에는 포함하지 않음
- 데이터 변환: 런 = (학습 시드 모델) × (블라인드 평가 시드 10개짜리 블록 5개), 태스크 = L2·L3·L5, 점수 = 완주율

### 기준선 통계 (`P7-stats-baseline.md`)
| 그룹 | IQM [95% CI] | 평균 | 챔피언 대비 개선 확률 [95% CI] |
|---|---|---|---|
| 챔피언 | 21.1% [18.9, 24.4] | 32.0% | – |
| L3 후보 | 38.9% [32.2, 45.6] | 44.7% | 0.81 [0.69, 0.92] |
| h256 PPO (시드 3) | 29.1% [25.2, 33.5] | 37.8% | 0.68 [0.58, 0.77] |
| h256 PPO 0회 대조군 (시드 3) | 21.3% [15.7, 26.1] | 29.3% | 0.50 [0.41, 0.59] |
