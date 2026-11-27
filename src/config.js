// ============================================================================
//  Virtual FSD Lab - 전역 설정 (CONFIG)
//  브라우저 성능이 부족하면 이 파일의 값만 조정하면 됩니다.
//  (NPC 수, 데이터셋 크기, 추론 주기, 카메라 해상도를 먼저 줄이세요.)
// ============================================================================

export const CONFIG = {
  // ---------------------------------------------------------------- 도로 ----
  road: {
    laneWidth: 3.5,          // 차선 너비 (m)
    lanesPerDirection: 2,    // 방향당 차선 수 (2 → 왕복 4차선)
    shoulder: 0.6,           // 갓길 폭 (m)
    sidewalkWidth: 3.0,      // 보도 폭 (m)
    sampleSpacing: 1.0,      // 도로 중심선 샘플 간격 (m)
    // 루프 A: 가로로 긴 둥근 사각형, 루프 B: 세로로 긴 둥근 사각형 → 4개의 교차로
    loopA: { halfW: 150, halfH: 60, radius: 30 },
    loopB: { halfW: 50, halfH: 130, radius: 30 },
    wiggleAmplitude: 5,      // 직선 구간에 넣는 S자 커브 크기 (m)
  },

  // ------------------------------------------------------ 교차로 회전 ----
  turns: {
    rightRadius: 5.5,        // 우회전 곡선 반경 (m) — 바깥 차선 → 바깥 차선
    leftRadius: 10.5,        // 좌회전 곡선 반경 (m) — 안쪽 차선 → 안쪽 차선 (비보호)
    leadOut: 40,             // 회전 경로 뒤에 붙는 진출 차선 구간 (m, 전방 탐색용)
    npcTurnProb: 0.4,        // NPC가 교차로에서 회전할 확률 (좌/우 반반)
    egoTurnProb: 0.6,        // 내비가 경로에 회전을 넣을 확률 (목적지가 다른 루프로)
    laneprepDist: 150,       // 회전 차선으로 미리 이동하기 시작하는 거리 (m)
    abortDist: 12,           // 이 거리 안에서도 회전 차선이 아니면 회전 취소 (m)
    yieldGap: 4.5,           // 비보호 좌회전: 맞은편 직진 차량 도착 예상 시간이 이보다 짧으면 양보 (s)
    blinkerLead: 1.5,        // 차선 변경·회전 몇 초 전부터 방향지시등 점멸 (s)
    blinkerMinDist: 12,      // 회전 방향지시등을 켜는 최소 거리 (정차 대기 중에도 켜지도록, m)
  },

  // --------------------------------------------------- 롱테일 돌발 상황 ----
  hazards: {
    enabled: true,
    brokenCar: {
      enabled: true,
      interval: 50,          // 고장 정차 차량 평균 출현 간격 (시뮬 s)
      aheadMin: 55,          // 자차 전방 배치 거리 범위 (m)
      aheadMax: 90,
      sameLaneProb: 0.7,     // 자차와 같은 차로에 배치할 확률
      maxLife: 60,           // 최대 유지 시간 (s), 자차가 지나간 뒤에는 바로 제거
    },
    dartPed: {
      enabled: true,
      crosswalkProb: 0.25,   // 무신호 횡단보도 접근 시 보행자 돌발 횡단 확률
      behindCarProb: 0.35,   // 정차 차량 옆을 지날 때 차량 앞에서 보행자가 튀어나올 확률
      speed: 2.2,            // 돌발 보행자 속도 (m/s)
      leadSec: 2.3,          // 자차 도착 몇 초 전 위치에서 출현 (회피 가능한 난이도)
      cooldown: 20,          // 최소 재발생 간격 (s)
    },
  },

  // ------------------------------------------------------------- 신호등 ----
  lights: {
    green: 12,               // 초록불 시간 (s)
    yellow: 3,               // 노란불 시간 (s)
    allRed: 2,               // 전방향 적색 (s)
  },

  // ------------------------------------------------------------- 보행자 ----
  pedestrians: {
    count: 14,               // 보행자 수
    walkSpeed: 1.3,          // 보행 속도 (m/s)
    radius: 0.35,            // 충돌 반경 (m)
  },

  // --------------------------------------------------------------- 차량 ----
  vehicle: {
    length: 4.5,             // 차량 길이 (m)
    width: 1.9,              // 차량 폭 (m)
    wheelBase: 2.7,          // 축간 거리 (m)
    maxSpeed: 15,            // 최고 속도 (m/s) ≈ 54 km/h
    maxAccel: 3.0,           // 최대 가속 (m/s²)
    maxBrake: 7.0,           // 최대 제동 감속 (m/s²)
    drag: 0.04,              // 주행 저항 계수
    maxSteerAngle: 0.55,     // 최대 조향각 (rad)
    steerRate: 1.6,          // 조향 민감도: 조향각 변화 속도 (rad/s)
    collisionMargin: 0.0,    // 충돌 판정 여유 (m, +면 더 민감)
  },

  // -------------------------------------------------------------- NPC ----
  npc: {
    count: 12,               // NPC 차량 수 (8~15 권장)
    styles: {                // 운전 성향별 파라미터
      safe:   { cruise: 9.5,  headway: 2.0, minGap: 4.0, label: '안전운전형' },
      normal: { cruise: 11.5, headway: 1.5, minGap: 3.0, label: '일반운전형' },
      fast:   { cruise: 13.5, headway: 1.1, minGap: 2.5, label: '빠른운전형' },
    },
    laneChangeProb: 0.004,   // 틱당 차선 변경 시도 확률
    inferenceHz: 15,         // NPC 신경망 추론 주기 (Hz, 배치 처리)
    datasetMax: 30000,       // NPC 학습 데이터 최대 샘플 수
    epochs: 30,
    batchSize: 128,
    learningRate: 0.002,
    respawnDelay: 2.0,       // 충돌한 NPC 리스폰 지연 (s)
  },

  // ------------------------------------------------------------- 센서 ----
  sensors: {
    camera: {
      width: 64,             // 가상 카메라 해상도 (가로)
      height: 64,            // 가상 카메라 해상도 (세로)
      fov: 70,               // 수직 화각 (deg)
      mountHeight: 1.45,     // 장착 높이 (m)
      pitchDeg: -4,          // 아래로 숙인 각도 (deg)
    },
    // 망원 카메라: 같은 위치에서 화각을 좁혀(24°) 전방 신호등·원거리 주행로를 확대 촬영 (프레임당 3KB)
    //  64×64 광각에서는 원거리 신호등이 몇 픽셀뿐이라 황색 인식 0% (4단계 실험)
    tele: {
      width: 32,
      height: 32,
      fov: 24,               // 수직 화각 (deg)
      pitchDeg: 3,           // 위로 든 각도 (deg): 신호등 높이를 화면 안에
    },
    sensorHz: 15,            // 센서 갱신 및 AI 추론 주기 (Hz)
    stackFrames: 3,          // LiDAR/Radar/IMU/내비 벡터를 최근 N개 센서 틱만큼 쌓아 입력 (시간 정보: 접근 속도, 요동)
    lidar: {
      rays: 28,              // LiDAR 측정 방향 수 (24~32)
      maxRange: 40,          // 최대 측정 거리 (m)
      fovDeg: 270,           // 측정 범위 (전방 중심, deg)
      noise: 0.02,           // 거리 비례 노이즈
    },
    radar: {
      range: 60,             // Radar 최대 거리 (m)
      fovDeg: 120,           // Radar 시야각 (전방 중심, deg)
      maxTargets: 5,         // 모델에 전달할 최대 객체 수
      noise: 0.15,           // 거리 노이즈 (m)
    },
    gps: { noise: 0.8, biasWalk: 0.05 },  // GPS 노이즈 (m), 바이어스 랜덤워크
    imu: { gyroNoise: 0.01, accNoise: 0.08, headingNoise: 0.01 },
  },

  // ------------------------------------------------- 데이터 수집 / 학습 ----
  data: {
    recordHz: 10,            // 카메라 데이터 기록 주기 (Hz)
    collectTarget: 6000,     // 전문가 데이터 수집 목표량 (프레임)
    datasetMax: 12000,       // 실험용 AI 데이터셋 최대 크기 (프레임, 메모리 ≈ 16KB/프레임: 광각+망원 이미지 15KB)
    initialOffsetProb: 0.7,  // 리스폰 시 차선 중심에서 벗어나 출발할 확률
    initialOffsetMax: 1.3,   // 초기 횡방향 오프셋 최대값 (m)
    initialHeadingMax: 0.18, // 초기 헤딩 오차 최대값 (rad)
    noiseProb: 0.35,         // 조향 노이즈(DART) 구간이 시작될 확률(초당)
    noiseSteer: 0.22,        // 조향 노이즈 크기
    noiseDuration: 0.7,      // 노이즈 지속 시간 (s)
    // DART 차선 복귀 집중 수집 (dartRecovery=true면 위의 무작위 조향 노이즈 대신 사용)
    //  안전한 일반 차로 주행 중 짧은 조향 외란으로 차선 중심에서 0.35~0.65m 밀어낸 뒤,
    //  외란 구간은 기록하지 않고 전문가가 중앙으로 되돌리는 복귀 구간만 가중치 2.5로 기록한다.
    dartRecovery: true,
    dartSteer: [0.20, 0.32],     // 외란 조향 크기 범위 (정규화 조향)
    dartPush: [0.6, 1.0],        // 외란 지속 시간 범위 (s)
    dartDev: [0.35, 0.65],       // 목표 횡방향 이탈 범위 (m): 도달하면 외란 조기 종료
    dartRecover: [1.5, 2.0],     // 복귀 기록 구간 (s): 최소 1.5초, 횡오차 ≤ 0.10m가 되거나 2.0초가 되면 종료
    dartRecoverTol: 0.10,        // 복귀 완료 판정 횡오차 (m)
    dartWeight: 2.5,             // 복귀 구간 프레임 샘플 가중치
    dartRatio: [0.20, 0.25],     // 전체 기록 중 복귀 샘플 비율 목표 범위 (직진 안정성 보호)
    dartMinSpeed: 4,             // 외란을 거는 최소 속도 (m/s)
    dartCooldown: 0.3,           // 복귀 종료 후 다음 외란까지 최소 간격 (s)
    valSplit: 0.15,          // 검증 데이터 비율
    chunkSize: 400,          // IndexedDB 저장 청크 크기 (프레임)
  },

  train: {
    learningRate: 0.001,     // 실험용 AI 학습률
    batchSize: 32,           // 배치 크기
    epochs: 6,               // 기본 에포크 수
    steerLossWeight: 2.0,    // 조향 손실 가중치 (가중 MSE)
    augmentBrightness: 0.15, // 밝기 지터 범위 (±15%, 광각·망원 카메라 공통)
    augmentContrast: 0.15,   // 대비 지터 범위 (±15%). 좌우 반전은 쓰지 않음(우측통행: 중앙선·갓길 위치가 뒤집힘)
    rangingNoise: 0.004,     // LiDAR/Radar 입력 가우시안 노이즈 σ (학습 배치에만, 정규화 단위: 0.004 ≈ LiDAR 0.16m). 5단계 0.015(≈0.6m)는 센서 손상
    bestCheckpoint: true,    // 학습 종료 시 검증 손실이 가장 낮았던 에포크의 가중치로 복원 (과적합 방지)
    // 신호 분류 손실의 클래스 가중치 [없음, 적색, 황색, 녹색]: 황색(약 5%)이 묻히지 않도록
    lightClassWeights: [0.5, 2.0, 4.0, 1.0],
    // 미래 조향 보조 타깃 [0.4초 뒤, 0.8초 뒤] 손실 가중치 (조향 손실 대비)
    //  Phase 2: 0 (타깃 제거 — 출력 층은 형식 호환을 위해 남지만 손실 0이라 공유 층에 영향 없음)
    futureSteerWeight: 0,
    steerBlend: 0,           // 미래 조향 블렌딩 (5단계 0.15). 미래 조향 타깃 제거에 따라 0
    auxLossWeight: 0.25,     // 보조 인지 헤드 손실 가중치: aux × (회귀 MSE + 0.5 × 신호 교차 엔트로피)
    pedalConflictWeight: 0.3, // 가속·제동 동시 출력 페널티 (가속 × 제동)
    longitudinal: 'pedals',  // 종방향 출력: 'pedals' = 페달 직접(BCE) | 'accel' = 원하는 가속도 1개 + 고정 페달 변환 (3단계 실험: 개선 없음 → 선택 사항)
    pedalLoss: 'bce',        // ('pedals' 모델용) 가속·제동 손실: 'bce'(권장) | 'mse'(구방식). 1단계 실험에서 MSE는 제동 헤드 붕괴
    brakePosWeight: 4.0,     // 제동 정답(>0.05)이 있는 프레임의 제동 손실 추가 가중치 (제동은 주행의 약 4%뿐)
    // 베끼기(copycat) 차단: 모델 입력에서 0으로 가릴 특징 그룹 (학습·추론 모두). 새로 처음부터 학습하는 모델에 적용되고
    // 모델 메타데이터에 저장되어, 불러온 모델은 자기가 학습된 설정을 그대로 사용한다.
    //  accelHist: IMU 종가속도 ×3프레임 — 직전 페달 조작의 '결과'라서 가속 ×21~27, 제동 ×5~10배 의존(1단계 실험)
    //  steerHist: 조향각 센서 ×3프레임 — DART 복귀 데이터에서 조향 ×6.4~9.9배 베끼기(5단계). 입력에서 0으로 가려 제거
    blockedInputs: ['accelHist', 'steerHist'],
    dartTrainWeight: null,   // 학습 시 DART 복귀 샘플(수집 가중치 = data.dartWeight) 가중치 덮어쓰기. null = 저장값 그대로, 0 = 학습·검증 배치에서 완전히 제외 (DART 분리 실험)
    teleInput: true,         // 새 모델에 망원 카메라 입력 가지 포함 여부 (false = 광각·LiDAR/Radar·상태 3입력, 데이터 형식은 그대로: 망원 분리 실험)
    viewFPSWhileTraining: 20, // 학습 중 메인 3D 화면 갱신 주기 (GPU를 학습에 양보)
    syncEveryBatches: 8,     // N배치마다 손실을 읽고 브라우저에 제어권 반환 (GPU 동기화 감소, 멈춤 방지)
    valMaxSamples: 1500,     // 검증 손실 계산에 쓰는 최대 샘플
  },

  // ------------------------------------------- AI 횡방향 제어 방식 ----
  //  'end2end': 신경망의 조향 출력을 그대로 사용
  //  'hybrid' : 신경망 보조 인지 헤드의 차선 오차·곡률 추론값 → PD + 곡률 피드포워드 제어기 (src/sim/lateralController.js)
  //             종방향(가속·제동)은 두 방식 모두 신경망 출력 그대로
  control: {
    // Phase 1 실측(같은 8시드): hybrid는 사건/km 4단계 17.2 → 100.6, v2 43.4 → 150.2로 악화.
    //  원인: 차선 오차 헤드가 학습 데이터에서는 상관 0.8이지만 AI 자신이 운전할 때는 상관 −0.3 (분포 이동) → 기본값 end2end
    lateral: 'end2end',
    omegaN: 1.4,             // 횡오차 2차계 고유진동수 (rad/s)
    zeta: 1.0,               // 감쇠비
    ffGain: 1.0,             // 곡률 피드포워드 배율
    laneFilterTau: 0.15,     // 추론 차선 오차 저역통과 시상수 (s)
    rateFilterTau: 0.25,     // 차선 오차 변화율 저역통과 시상수 (s)
    minSpeed: 4,             // 게인 스케줄링 최저 속도 (m/s): 저속에서 게인 폭주 방지
    turnBlendStart: 15,      // 회전 시작 15m 전부터 end2end 조향으로 섞기 시작
    turnBlendFull: 4,        // 4m 전부터(그리고 회전 구간 안) end2end 100%
  },

  // ---------------------------------------------------------- DAgger ----
  dagger: {
    framesPerRound: 1500,    // DAgger 1회당 추가할 교정 데이터 최대량
    keepRandomProb: 0.35,    // 불일치가 작은 프레임도 보관할 확률
    disagreeThreshold: 0.15, // AI-전문가 행동 차이 임계값 (이상이면 무조건 보관)
    roundSeconds: 90,        // 자동 성장 루프의 DAgger 주행 시간 (시뮬 초)
  },

  // ------------------------------------------- 사고 시 전문가 피드백 ----
  feedback: {
    preCrashSeconds: 4,      // 사고 직전 분석/저장 구간 (s)
    incidentWeight: 3.0,     // 사고 직전 프레임 샘플 가중치
    instantFineTune: true,   // 사고 직후 즉시 교정 학습
    fineTuneBatches: 25,     // 즉시 교정 학습 배치 수
    replayDemo: true,        // 사고 직전 상황 재연 → 전문가 시범 데이터 생성
    replaySeconds: 8,        // 재연 시범 길이 (s)
    snapshotEvery: 1.0,      // 월드 스냅샷 주기 (s)
    maxIncidents: 40,        // 보관할 사고 리포트 수
  },

  // ------------------------------------------------------------- 평가 ----
  eval: {
    seed: 20261124,          // 벤치마크 고정 시드 (버전 간 공정 비교)
    seconds: 90,             // 벤치마크 주행 시간 (시뮬 초)
    tripLength: 350,         // 목적지까지 거리 (m)
    stallSeconds: 15,        // 이유 없이 정지 시 실패 판정 (s)
    hardBrakeDecel: 5.0,     // 급제동 판정 (m/s²)
    hardSteerRate: 1.2,      // 급조향 판정 (조향각 rad/s)
  },

  // ------------------------------------------------------- 화면/UI 갱신 ----
  ui: {
    sensorPanelMs: 66,       // 센서 패널(카메라·LiDAR·Radar·계기) 갱신 간격 (ms)
    hudMs: 100,              // 상단 배지·버튼 상태 갱신 간격 (ms)
    slowMs: 400,             // 상태판·탭 갱신 간격 (ms)
    cameraPreviewMs: 66,     // 기록/추론이 없을 때 AI 카메라 미리보기 렌더 간격 (ms)
    saliencyHz: 4,           // AI 시선 히트맵(Grad-CAM) 계산 주기 (Hz)
  },
  render: {
    antialias: true,         // 메인 3D 화면 안티에일리어싱 (AI 카메라와 무관)
    maxPixelRatio: 1.5,      // 메인 3D 화면 최대 픽셀 비율 (AI 카메라와 무관)
  },

  // --------------------------------------------- 자가진화 엔진 (OpenAI-ES) ----
  //  engine: 'evo' = 자가진화 AI (보상만으로 진화, 기본), 'bc' = 기존 모방학습 (BC/DAgger)
  engine: 'ppo',   // 'ppo' = V3 PPO (물리 센서, 기본: 챔피언 관전·평가)
  evo: {
    // v2: 4단계 커리큘럼 (src/ai/scenarios.js의 STAGES에 단계별 환경·채점·졸업 기준)
    population: 24,          // 세대당 개체 수 N = 대칭 쌍 12개 (+ε 12, −ε 12)
    sigma: 0.025,            // 변이 가우시안 노이즈 σ (v1 0.08 → 축소: 탐색 안정화)
    learningRate: 0.02,      // 평균 가중치 Adam 학습률
    l2: 0.002,               // 가중치 감쇠
    scenarios: 4,            // 세대당 공통 학습 시나리오 수 (모든 개체 동일, 세대마다 순환)
    seedBase: 700001,        // 학습 시나리오 시드
    valSeeds: [910001, 910019, 910037, 910049, 910061, 910079, 910087, 910099],   // 고정 검증 시드 8개 (챔피언·졸업 후보 판정)
    testSeeds: [960011, 960023, 960041, 960053, 960071, 960083, 960097, 960101],  // 졸업 시험 시드 8개 (학습·검증에 미사용)
    gateSeeds: 50,           // 졸업 게이트: 처음 보는 시드 50개 (단계의 gate50이 켜져 있을 때)
    initSeed: 1, noiseSeed: 2024,
    // 학습 채점 엄격도 커리큘럼: 0(완화: 이탈 1.3m·1초, σ 0.8)에서 시작해 학습 평균 주행 ≥ 400m마다 +0.1 → 1(단계 기준)
    //  검증·졸업 시험은 항상 단계 기준(1). harshStart 1 + harshRamp false = 처음부터 엄격 (ES가 출발하지 못함: 실측)
    harshStart: 0, harshRamp: true, harshRampStep: 0.1, harshRampDist: 400, harshRampStreak: 10,   // 10세대 연속 통과 시에만 +0.1
    sliceMs: 30,             // 브라우저: 이 시간마다 화면에 양보
    autosaveEvery: 2,        // 2세대마다 진화 상태 자동 저장 (IndexedDB: Safari localStorage 5MB 한도와 무관)
    // 모바일 경량 모드 (iPhone 등): 모바일 기기 접속 시 자동으로 켜짐
    //  개체 24(대칭 12쌍: 기울기 추정 정확도 유지) · 학습 시나리오 1 또는 2 · 검증 시드 4 · 세대 사이 200ms 휴식
    //  (개체 12로 줄였던 이전 설정은 2단계 8.5만 파라미터에서 3,179세대 동안 정체 — iPhone 실측)
    mobileLite: false,
    lite: { population: 24, scenarios: 1, valSeeds: 4, restMs: 200 },
    // 2단계 이상 정체 판정 보조 (1단계는 STAGES[1].grade의 저속 규칙)
    stallSeconds: 3,
  },



  // ------------------------------------------------------- 시뮬레이션 ----
  sim: {
    physicsHz: 30,           // 물리 업데이트 주기
    targetFPS: 60,           // 화면 업데이트 목표 FPS
    maxStepsPerFrame: 8,     // (구버전 호환용) 프레임당 최대 물리 스텝
    frameBudgetMs: 28,       // 프레임당 시뮬레이션 계산 시간 예산 (ms). 넘으면 다음 프레임으로 넘김 → 화면 멈춤 방지
    frameBudgetBehindMs: 70, // 목표 배속에 못 미칠 때의 프레임당 예산 (화면이 멈추지 않는 범위에서 시뮬레이션 우선)
    viewFPSBehind: 15,       // 목표 배속 미달 시 메인 3D 화면 갱신 주기 상한
    pumpSliceMs: 12,         // 프레임 사이 빈 시간에 실행하는 시뮬레이션 조각 길이 (ms)
    minRenderScale: 0.5,     // 성능 조절기가 낮출 수 있는 메인 화면 해상도 하한 (AI 카메라와 무관)
    seed: 12345,
  },
};

// 파생 값
CONFIG.road.halfRoad = CONFIG.road.laneWidth * CONFIG.road.lanesPerDirection;
CONFIG.sim.dt = 1 / CONFIG.sim.physicsHz;

// 모바일 기기 감지 시 메모리 한도 축소 + 가벼운 화면 갱신 (탭 메모리 초과·발열·끊김 방지).
// 터치 지원·iOS 또는 화면 폭 768px 이하. 월드·데이터셋·렌더러 생성 전에 호출해야 적용된다.
// AI 입력(카메라 64×64·센서 주기·스태킹)은 바꾸지 않는다 → 학습 품질과 데이터 형식은 데스크톱과 같다.
export const MOBILE_LIMITS = { datasetMax: 6000, batchSize: 16, npcCount: 6 };
// iOS/Safari(WebKit) 판별: packed 텍스처 셰이더 링크 오류는 WebKit에서만 발생 (안드로이드 Chrome은 packing 유지 → 빠름)
export function isWebKit() {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent;
  return /iP(hone|ad|od)/.test(ua) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1) || (/AppleWebKit/.test(ua) && !/Chrome|Chromium|Edg|Android|OPR/.test(ua));
}
export function isMobileDevice() {
  if (typeof window === 'undefined') return false;
  const iOS = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  return iOS || (navigator.maxTouchPoints || 0) > 0 || window.innerWidth <= 768;
}
export function applyMobileLimits() {
  if (!isMobileDevice()) return false;
  CONFIG.data.datasetMax = MOBILE_LIMITS.datasetMax;
  CONFIG.data.collectTarget = Math.min(CONFIG.data.collectTarget, MOBILE_LIMITS.datasetMax);
  CONFIG.train.batchSize = MOBILE_LIMITS.batchSize;
  CONFIG.npc.count = MOBILE_LIMITS.npcCount;
  // 화면 부하: 메인 3D 30fps·픽셀 비율 1·안티에일리어싱 끔, 패널·배지 갱신 주기 완화
  CONFIG.sim.targetFPS = 30;
  CONFIG.sim.minRenderScale = 0.4;
  CONFIG.render.antialias = false;
  CONFIG.render.maxPixelRatio = 1;
  CONFIG.ui.sensorPanelMs = 125;
  CONFIG.ui.hudMs = 250;
  CONFIG.ui.slowMs = 1000;
  CONFIG.ui.cameraPreviewMs = 200;     // 기록하지 않는 틱의 미리보기만 줄임 (기록·추론 프레임은 그대로)
  CONFIG.ui.saliencyHz = 2;
  CONFIG.train.valMaxSamples = 600;    // 검증 손실 계산량 축소 (에포크 끝 멈춤 감소)
  return true;
}
