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
