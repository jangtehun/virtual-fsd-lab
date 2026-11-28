# 제3자 오픈소스 사용 기록

이 저장소는 아래 프로젝트의 **코드를 복사하거나 포함하지 않았습니다.** 공개된 데이터 형식·수식·설계 개념을 읽고 JavaScript로 독립 구현했습니다. 출처와 라이선스를 기록합니다.

| 프로젝트 | 라이선스 | 사용 방식 | 이 저장소의 해당 파일 |
|---|---|---|---|
| [ika-rwth-aachen/simple-scenario](https://github.com/ika-rwth-aachen/simple-scenario) (© 2025 Institute for Automotive Engineering, RWTH Aachen University) | MIT (+ 제3자 commonroad-io BSD-3, 미사용) | JSON 시나리오 구조 개념, 주변 차량의 지연 후 일정 가속 프로파일, 끝점 횡속도·횡가속 0인 5차 다항식 차선 변경 수식 | `src/scenarios/generator.js` |
| [ika-rwth-aachen/scenario-generator](https://github.com/ika-rwth-aachen/scenario-generator) | Apache-2.0 (NOTICE 파일 없음) | Trajectories JSON 데이터 형식(time_s, x_m, y_m, speed_mps, yaw_rad, detected, dimensions)과 가져오기 제한값. 테스트 픽스처 `tests/fixtures/sg-trajectories-official.json`은 개발 환경에서 이 프로젝트의 Python 코드(`Trajectory.as_moving_series`, `write_trajectory_json`)로 생성한 출력 데이터 | `src/scenarios/importTrajectories.js`, `scripts/import-scenario.mjs` |
| [roeihemo-cmd/LISA](https://github.com/roeihemo-cmd/LISA) | **확인 불가** (README 배지만 있고 LICENSE 파일 없음) | 코드 미사용. 공개 README의 "Truth vs Perception" 설계 개념만 참고 | `src/sensors/sensorSuite.js`(trace), `tests/sensor-trace.mjs` |
| [google-research/rliable](https://github.com/google-research/rliable) | Apache-2.0 (보관 처리) | 지표 정의(IQM, 층화 부트스트랩, 개선 확률, 성능 프로필) 재구현. 런타임 의존성 아님. 개발 환경에서 결과 교차 검증에만 사용 | `scripts/lib/rlstats.mjs` |
