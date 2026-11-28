# P13 Phase 1 실행 상태 — 2단계에서 중단 (사전 등록 §6)

사전 등록: `experiments/oss/P13_PREREG.md`, 고정 커밋 `a6102b1a2de835797f85018c29574c9633a5f23e`

| 단계 | 결과 |
|---|---|
| 1a `--arm N --upd 0` 계측 켬/끔 | **일치**. `results.json`(minutes 제외)·`failure-buffer-meta.json`·`config.json`·`model.json`(trainedAt 제외) 모두 동일 |
| 1b `--arm M --upd 0` 계측 켬/끔 (단계 0 BC 795스텝 포함) | **일치**. 위 4개 + `replay-meta.json` 모두 동일. BC 이후 가중치까지 같다 |
| 1c `--arm M --upd 0 --yellowLabel R1` (기록용) | 레이블 계산 24,000개 중 R0와 다른 것 **0개**. 단계 0 시범은 도시 세계(황색 3.0초)이므로 예상과 같다. 1b(켬)와의 차이는 `config.yellowLabel` 필드뿐 |
| 2 대조 재현, 계측 끔 (M seed 4, 60업데이트) | **P9-verify/M-seed4와 완전 일치**. `results.json` 전체(eval·weightDelta·curve·failureBuffer)·`model.json`·`failure-buffer-meta.json`·`config.json`·`replay-meta.json` |
| 2 대조 재현, 계측 켬 | **실패 — 첫 업데이트에서 `ReferenceError: auxF is not defined`로 종료** |
| 3 처리 6시드 | 실행 안 함(중단) |
| 4 평가·통계 | 대조 M 6개 도로별 재평가만 완료(`eval/control-M.json`, P9 캐시와 요약·도로별 결과 동일). 처리군 없음 |

## 중단 원인

- `scripts/exp-preserve.mjs` 203행 `let auxF = 0;`이 `if (u >= P.critWarm) { … }` 블록 안에 선언돼 있다.
- P10에서 추가한 계측 기록(`INSTR.logUpdate`, 221행)은 그 블록 밖에서 `auxF`를 참조한다. 그래서 계측을 켠 다중 업데이트 실행만 u = 0에서 예외로 끝난다.
- 기본 경로(계측 끔)는 영향이 없다. 위 표대로 P9와 비트 단위로 같다.
- 이 경로(계측 + 다중 업데이트)는 P10부터 'not_measured'(미실행)로 기록돼 있던 부분이다.
  - P11 드라이런은 `exp-preserve.mjs`를 직접 실행하지 않고 같은 형식의 기록을 별도로 흉내 냈다.
  - 정적 가드 검사는 'INSTR 가드 안' 여부만 봤고, 변수 범위 오류는 잡지 못했다.

## 수정안 (적용 전 — 사용자 승인 필요)

1. `let auxF = 0;`을 바로 위 `let auxR = 0, auxD = 0;`과 같은 위치(블록 밖)로 옮긴다.
   - 기본 경로에서 `auxF`는 블록 안에서만 쓰이므로 계산은 바뀌지 않는다.
2. 재발 방지:
   - 정의되지 않은 변수 참조를 잡는 정적 검사(예: ESLint `no-undef`)를 `exp-preserve.mjs`에 대한 테스트로 추가한다.
3. 재개 순서(사전 등록 §3을 그대로 따름):
   1. 1b 계측 켬/끔을 다시 확인한다(수정 후 코드).
   2. 2단계를 계측 켬으로 다시 실행해 P9와 비교한다(계측 끔은 이미 일치).
   3. 이후 처리 6시드를 실행한다.

## 무결성

- 챔피언·L3 후보 SHA-256 4/4 OK.
- 진행 중 프로세스 없음.
- 계측 켬 실패 실행의 부분 산출물(`repro/on/M-seed4/config.json`·`replay-meta.json`, `repro/inst-M-seed4/manifest.json`·`periodic-eval.jsonl`·`ckpt-start.json`)은 그대로 보존했다(덮어쓰지 않음).

## 수정 및 재개 (사용자 승인 2026-11-28)

1. `scripts/exp-preserve.mjs`: `let auxF = 0;`을 `if (u >= P.critWarm)` 블록 밖으로 옮겨 `let auxR = 0, auxD = 0, auxF = 0;`으로 합쳤다.
   - 블록 안의 `auxF` 사용은 그대로이므로 기본 경로 계산은 바뀌지 않는다.
   - 수정 후 재실행 1b와 2단계로 확인한다.
2. `tests/static-undef.mjs` 추가.
   - ESLint 9.15.0 `no-undef`(개발 의존성 `eslint@9.15.0`·`globals@15.12.0` 추가, 런타임 번들 영향 없음)로 아래 파일의 정의되지 않은 참조를 검사한다:
     - `exp-preserve.mjs`, `instrument.mjs`, `yellowRule.mjs`, `rlstats-ext.mjs`, `evalSuite.mjs`
     - `ppo.js`, `env.js`, `expert.js`
   - 음성 대조로 수정 전 커밋(66a3deb)의 `auxF`(221행) 오류가 검출되는지 확인한다.
3. 회귀: 기존 테스트 11종 + `static-undef` 전부 통과, P11 드라이런 28검사 통과, 모델 해시 4/4 OK.
4. 재개 순서:
   - 1b 재확인 → `onoff2/`
   - 2단계 계측 켬 재실행 → `repro/on2/`, 계측은 `repro/inst2-M-seed4/`
   - 처리 6시드 → `treat/`
   - 도로별 재평가·통계
   - 기존 산출물은 덮어쓰지 않는다.

## 재개 결과

| 단계 | 결과 |
|---|---|
| 1b 재확인(수정 후) `onoff2/` | 계측 켬/끔 5개 파일 모두 일치. 수정 전 1b(끔)와도 동일 |
| 2단계 계측 켬 `repro/on2/` (60업데이트) | **P9-verify M-seed4와 일치**(사전 등록 범위: `results.json` eval·weightDelta·curve + `model.json`·`failure-buffer-meta.json`·`config.json`·`replay-meta.json`). 같은 코드의 계측 끔 재현(`repro/off/`)과는 **전체 파일 완전 동일**. 다중 업데이트 학습에서 계측이 결과를 바꾸지 않음을 실측 확인 |
| 참고 | 전체 `results.json` 비교에서 `failureBuffer.rounds` 필드가 P9-verify에는 없다. P9-verify 이후 커밋 `6a9ccbc`에서 추가된 기록 필드이고, 나머지 `failureBuffer` 내용은 같다(동작 차이 아님) |
| 계측 산출 | `repro/inst2-M-seed4/`: updates.jsonl 60줄 · periodic-eval 7회 · 진단 체크포인트 7개 · 학습 시드 862개, 검증·모니터·평가 범위 겹침 0 |
| 3단계 처리 6시드 | 실행 시작 (`treat/`, 계측 `treat/inst-MY-seed{4..9}/`) |
| 3단계 처리 6시드 | 완료(`treat/M-seed{4..9}`, 각 약 15분, 오류 없음). 실제로 바뀐 레이블 시드당 138~310개 |
| 4단계 평가·통계 | 완료. 1차 **결론 불가**(−6.5%p [−13.2, +0.2]), 비열등 **미확인**(L2 완주·L3/L5 완주·이탈). 보고서 `experiments/oss/P13_PHASE1_RESULTS.md` |
