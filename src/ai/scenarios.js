// ============================================================================
//  자가진화 v2 커리큘럼 시나리오 (4단계)
//
//  1단계 극악·엄격 차선/코너링: 시드마다 새로 생성하는 급커브·연속 S자·곡률 급변 폐곡선 코스(교차로·신호·NPC 없음),
//         비스듬한 출발(횡오차 ±0.45m, 헤딩 ±15°), LiDAR 노이즈 0.005, 노면 마찰·조향·구동 무작위화
//  2단계 신호등·교차로 회전·정적 장애물 (도시 맵, 정지선 30~50m 전 출발 ≥ 50%)
//  3단계 출퇴근 러시: 고밀도 NPC + 앞차 예고 없는 급정거 + 인접 차로 기습 끼어들기
//  4단계 지옥 모드: 주행 차로를 막은 다중 추돌 사고(차선 변경 강제) + 꼬리물기로 막힌 교차로
//
//  여기 있는 것은 '환경'과 '채점 기준'뿐이다. AI 입력·제어에는 관여하지 않는다.
// ============================================================================
import { CONFIG } from '../config.js';
import { RoadNetwork, Path } from '../world/roadNetwork.js';
import { World } from '../world/world.js';
import { createVehicle } from '../world/vehicle.js';
import { RNG, wrapAngle } from '../util/math.js';
import { pendingTurn } from '../agents/route.js';

const DEG = Math.PI / 180;

// ------------------------------------------------------------ 단계 정의 ----
const BASE_GRADE = {
  progress: 1.5,        // 전진 1m당 (차선 중앙 계수 곱)
  laneSigma: 0.35,      // 중앙 계수 exp(-(e/σ)²): 35cm에서 37%, 70cm에서 2%
  vCap: 14,             // 전진 보상에 반영하는 최대 속도 (과속 추가 보상 없음)
  steerJerk: 0.15,      // 조향 변화량 페널티 (센서 틱당 |Δsteer|)
  departM: 0.75,        // 차선 이탈 판정 거리 (가장 가까운 같은 방향 차선 중심 기준)
  departSec: 0.3,       // 이탈 지속 시간 → 즉사
  deathPenalty: -50,
  minSpeed: 5.0,        // 저속 판정 속도
  minSpeedSec: 1.5,     // 저속 지속 → 정체 즉사
  redWaitReward: 0.15, redWaitMaxTicks: 100, redStopZone: 12,
  turnPenalty: -40,     // 내비 회전 명령 위반 (회전 차선 미진입·직진)
};
export const STAGES = {
  1: {
    id: 1, label: '1', name: '1단계 · 극악 코스 차선·코너링 (1차선)', inputs: ['ranging', 'speed', 'delta'], camera: false, world: 'track',
    // 방향당 1차선 코스 (공식): LiDAR는 차선 페인트를 볼 수 없어 2차선에서는 차선 선택이 학습되지 않음 (실측) → 차선 선택은 카메라가 있는 2단계로
    trackLanes: 1,
    episodeSeconds: 60, lidarNoise: 0.005, randomizeDynamics: true,
    spawn: { lat: 0.45, headingDeg: 15, outwardDeg: 6, speed: [9, 12], trainInnerLane: 0.7 },
    grade: { ...BASE_GRADE },
    // 학습 시나리오 채점 엄격도 커리큘럼의 출발점 (엄격도 0). 엄격 기준에서 시작하면 모든 개체가 2~3초 안에 죽어 ES가 출발하지 못함 (실측)
    relaxedGrade: { departM: 1.3, departSec: 1.0, laneSigma: 0.8 },
    // 졸업: 검증 8 → 시험 8 → 처음 보는 50시드 게이트 (이탈 0)
    graduation: { laneErrCm: 25, departures: 0, corr: -0.7, dist: 500 }, gate50: true,
  },
  2: {
    id: 2, label: '2a', name: '2a단계 · 도시 2차선 차선 유지·교차로 통과', inputs: ['ranging', 'speed', 'delta', 'nav', 'camera', 'tele'], camera: true, world: 'city',
    // 신호 항상 녹색 · 정적 장애물·NPC·보행자 없음 → 차선 선택(안쪽 60%)·교차로 통과·회전 지시에 집중
    episodeSeconds: 60, npcCount: 0, pedCount: 0, broken: false, dart: false, turns: true,
    lightTiming: { alwaysGreen: true },
    innerLane: 0.6, stopLineSpawn: 0.5, stopLineDist: [25, 60], curveApproach: 0.2,
    visualDR: { brightness: 0.2, contrast: 0.2, pixelNoise: 0.02 },
    lidarNoise: 0.005, randomizeDynamics: true,
    spawn: { lat: 0.3, headingDeg: 6, outwardDeg: 4, speed: [8, 11] },
    grade: { ...BASE_GRADE, deathPenalty: -50, turnPenalty: -60, overtakeSec: 6, overtakeLook: 35, navLaneChangeSec: 3, stallNeedsGo: true, minSpeed: 0.5, minSpeedSec: 3 },
    relaxedGrade: { departM: 1.3, departSec: 1.0, laneSigma: 0.8 },
    // 학습 채점 엄격도 0.5에서 출발 (이탈 약 1.0m·0.65초, σ 약 0.58): 1단계 챔피언은 이미 실력이 있으므로 가장 느슨한 0에서 시작할 필요가 없음
    //  (iPhone 실측: 엄격도 0에서 307세대 → 좌우로 흔들리며 1.3m 한도 안에서만 버티는 습관, 검증 차선 오차 54cm)
    strictStart: 0.5,
    rampDist: 200,
    // 졸업 (검증 → 시험 8 → 처음 보는 50시드): 평균 차선 오차 ≤ 28cm, 차선·도로 이탈 0, 회전 위반 0 (충돌·정체 포함 모든 실패 0)
    graduation: { laneErrCm: 28, noFailures: true }, gate50: true,
  },
  3: {
    id: 3, label: '2b', name: '2b단계 · 극한 신호·딜레마 존·장애물 (2a 계승)', inputs: ['ranging', 'speed', 'delta', 'nav', 'camera', 'tele'], camera: true, world: 'city',
    episodeSeconds: 60, npcCount: 0, pedCount: undefined, broken: true, dart: false, turns: true,
    lightTiming: { yellow: 1.5 },          // 황색 1.5초 (딜레마 존)
    innerLane: 0.6,                        // 안쪽 차선 출발 비율 (차선 페인트를 읽어야 생존)
    stopLineSpawn: 0.65, stopLineDist: [25, 45],
    dilemma: 0.5,                          // 정지선 출발 중 정지선 도달 0.3~2.5초 전에 초록→황색으로 바뀌도록 위상 설정하는 비율
    curveApproach: 0.2,                    // 급커브를 빠져나오자마자 교차로가 나오는 위치에서 출발
    laneObstacle: 0.2,                     // 자차 차로 전방 50~90m 고장 차량 점유
    visualDR: { brightness: 0.2, contrast: 0.2, pixelNoise: 0.02 },   // 시드별 조명 밝기·대비 ±20%, 프레임별 픽셀 노이즈
    lidarNoise: 0.005, randomizeDynamics: true,
    spawn: { lat: 0.3, headingDeg: 6, outwardDeg: 4, speed: [8, 11] },
    // 엄격 기준 (검증·졸업 시험은 항상 이 값). 신호: 적색 중 앞범퍼가 정지선을 0.1m 넘으면 −60 즉사 (세계의 '중심 통과' 판정 대신)
    grade: {
      ...BASE_GRADE, deathPenalty: -50, turnPenalty: -60, redPenalty: -60, redRule: true, redLineTol: 0.1,
      stopZone: [0.5, 3.5], greenStartSec: 1.5, greenStartSpeed: 3.0,
      overtakeSec: 6, overtakeLook: 35, navLaneChangeSec: 3,
      stallNeedsGo: true, minSpeed: 0.5, minSpeedSec: 3,
    },
    relaxedGrade: { departM: 1.3, departSec: 1.0, laneSigma: 0.8, redLineTol: 1.5, greenStartSec: 3.0 },
    rampDist: 250,                         // 엄격도 상승 조건: 학습 시나리오 평균 주행 ≥ 250m (신호 대기로 1단계보다 짧음) 10세대 연속
    graduation: { laneErrCm: 28, stopDistM: 3.0, reactionSec: 1.0, noFailures: true }, gate50: true,
  },
  4: {
    id: 4, label: '3', name: '3단계 · 러시아워 (급정거·끼어들기)', inputs: ['ranging', 'speed', 'nav', 'camera', 'tele', 'delta'], camera: true, world: 'city',
    episodeSeconds: 60, npcCount: 20, broken: true, dart: true, turns: true, stopLineSpawn: 0.3, events: { suddenBrake: true, cutIn: true },
    spawn: { lat: 0.3, headingDeg: 6, outwardDeg: 4, speed: [8, 11] }, randomizeDynamics: true,
    grade: { ...BASE_GRADE, departSec: 2.0, stallNeedsGo: true, minSpeed: 0.5, minSpeedSec: 3, overtakeSec: 6, overtakeLook: 35 },
    graduation: { collisionsPerKm: 0.5, dist: 400 },
  },
  5: {
    id: 5, label: '4', name: '4단계 · 지옥 모드 (사고 차로 폐쇄·꼬인 교차로)', inputs: ['ranging', 'speed', 'nav', 'camera', 'tele', 'delta'], camera: true, world: 'city',
    episodeSeconds: 75, npcCount: 20, broken: true, dart: true, turns: true, stopLineSpawn: 0.3, events: { suddenBrake: true, cutIn: true, accident: true, gridlock: true },
    spawn: { lat: 0.3, headingDeg: 6, outwardDeg: 4, speed: [8, 11] }, randomizeDynamics: true,
    grade: { ...BASE_GRADE, departSec: 2.0, stallNeedsGo: true, minSpeed: 0.5, minSpeedSec: 3, overtakeSec: 6, overtakeLook: 35 },
    graduation: null,
  },
};
export const MAX_STAGE = 5;
// 화면 표시용 단계 이름 (내부 번호 1·2·3·4·5 = 1·2a·2b·3·4단계)
export const stageLabel = (n) => (STAGES[n] && STAGES[n].label) || String(n);

// ----------------------------------------------------- 1단계 극악 코스 ----
// 극좌표 폐곡선 r(θ) = R0·(1 + c·Σ a_k cos(kθ + φ_k)), k = 2..9 → 연속 S자·급커브.
// c는 '최소 곡률 반경 ≥ minR'을 만족하는 최댓값 근처로 잡는다 (가능한 한 가혹하게).
export function buildTrackPath(seed, minR = 24) {
  const r = new RNG(seed * 2654435761 >>> 0);
  const R0 = r.range(120, 160);
  const H = [];
  for (let k = 2; k <= 9; k++) H.push({ k, a: r.range(0.3, 1) / Math.pow(k, 0.8), ph: r.range(0, 2 * Math.PI) });
  const N = 4000;
  const shape = (c) => {
    const pts = []; let minRad = Infinity, minRr = Infinity;
    for (let i = 0; i < N; i++) {
      const th = (2 * Math.PI * i) / N;
      let f = 0, f1 = 0, f2 = 0;
      for (const h of H) { const a = h.k * th + h.ph; f += h.a * Math.cos(a); f1 -= h.a * h.k * Math.sin(a); f2 -= h.a * h.k * h.k * Math.cos(a); }
      const rr = R0 * (1 + c * f), r1 = R0 * c * f1, r2 = R0 * c * f2;
      const kap = (rr * rr + 2 * r1 * r1 - rr * r2) / Math.pow(rr * rr + r1 * r1, 1.5);
      if (Math.abs(kap) > 1e-9) minRad = Math.min(minRad, 1 / Math.abs(kap));
      minRr = Math.min(minRr, rr);
      pts.push([rr * Math.cos(th), rr * Math.sin(th)]);
    }
    return { pts, minRad, ok: minRad >= minR && minRr > 0.35 * R0 };
  };
  let lo = 0, hi = 1.2;
  for (let it = 0; it < 22; it++) { const m = (lo + hi) / 2; if (shape(m).ok) lo = m; else hi = m; }
  const { pts, minRad } = shape(lo * r.range(0.92, 1.0));
  // 균일 재샘플링 (1m)
  const cum = [0];
  for (let i = 1; i <= N; i++) { const a = pts[i - 1], b = pts[i % N]; cum.push(cum[i - 1] + Math.hypot(b[0] - a[0], b[1] - a[1])); }
  const L = cum[N], M = Math.round(L / CONFIG.road.sampleSpacing);
  const xs = [], zs = [];
  let k = 0;
  for (let i = 0; i < M; i++) {
    const s = (i * L) / M;
    while (cum[k + 1] < s) k++;
    const t = (s - cum[k]) / (cum[k + 1] - cum[k] || 1), a = pts[k], b = pts[(k + 1) % N];
    xs.push(a[0] + (b[0] - a[0]) * t); zs.push(a[1] + (b[1] - a[1]) * t);
  }
  const path = new Path(0, xs, zs);
  path.name = 'T'; path.minRadius = minRad;
  return path;
}

// 코스 도로망: RoadNetwork 인터페이스를 그대로 제공 (교차로·횡단보도·건물 없음, 양쪽 연석만 → LiDAR가 감지)
export function buildTrackNetwork(seed, lanes = CONFIG.road.lanesPerDirection, minR = 24) {
  const net = Object.create(RoadNetwork.prototype);
  net.paths = [buildTrackPath(seed, minR)];
  net.lanes = lanes;   // 방향당 차선 수 (진단용 1차선 코스 가능)
  net.halfRoad = CONFIG.road.laneWidth * lanes;
  net.edge = net.halfRoad + CONFIG.road.shoulder;
  net.boxHalf = net.edge + 0.4;
  net.intersections = []; net.crosswalks = []; net.connectors = []; net._connIndex = new Map(); net.buildings = [];
  net._buildCurbs();
  net.isTrack = true; net.trackSeed = seed;
  return net;
}
const trackCache = new Map();
export function getTrack(seed, lanes = CONFIG.road.lanesPerDirection, minR = 24) {
  const key = `${seed}:${lanes}:${minR}`;
  if (!trackCache.has(key)) {
    if (trackCache.size > 24) trackCache.delete(trackCache.keys().next().value);
    trackCache.set(key, buildTrackNetwork(seed, lanes, minR));
  }
  return trackCache.get(key);
}

// ------------------------------------------------------------ 채점 도우미 ----
// 가장 가까운 '같은 방향' 차선 중심까지의 횡오차 (진행 방향 오른쪽 +). 회전 경로에서는 회전 경로 중심 기준.
export function laneErrorNearest(world, car) {
  const net = world.network;
  if (net.isConnector(car.route.path)) return car.d - car.refOffset;
  const dir = car.route.dir;
  let best = Infinity;
  for (let l = 0; l < (net.lanes ?? CONFIG.road.lanesPerDirection); l++) {
    const e = (car.d - net.laneOffset(dir, l)) * dir;
    if (Math.abs(e) < Math.abs(best)) best = e;
  }
  return best;
}
export function laneIndexNearest(world, car) {
  const net = world.network, dir = car.route.dir;
  let best = 0, bd = Infinity;
  for (let l = 0; l < (net.lanes ?? CONFIG.road.lanesPerDirection); l++) { const e = Math.abs(car.d - net.laneOffset(dir, l)); if (e < bd) { bd = e; best = l; } }
  return best;
}

// 지정 위치에 차량 배치 (s: 경로 호 길이, lat: 차선 중심 기준 진행 방향 오른쪽 + 오프셋)
export function placeCar(world, car, { pathId, dir, lane, s, lat = 0, headingErr = 0, speed = 0 }) {
  const net = world.network, path = net.paths[pathId];
  const off = net.laneOffset(dir, lane);
  const pt = path.pointAt(s, off + dir * lat);
  const base = path.pointAt(s);
  car.x = pt.x; car.z = pt.z;
  car.h = wrapAngle((dir > 0 ? base.heading : base.heading + Math.PI) + headingErr);
  car.route = { path: pathId, dir, lane }; car.refOffset = off; car.lcDir = 0;
  car.v = speed; car.steerAngle = 0; car.accel = 0; car.yawRate = 0; car.latAccel = 0;
  car.controls = { steer: 0, throttle: 0, brake: 0 };
  car.alive = true; car.respawnTimer = 0; car.stopTimer = 0; car.idx = -1; car._prevStop = undefined;
  car.plan = null; car.planInter = -1; car.lcPending = null; car.blinker = 0;
  world.updateProjection(car);
}

// ------------------------------------------------------ 에피소드 월드 ----
// 같은 (단계, 시드) → 같은 코스·출발 자세·마찰·교통·이벤트 (결정론)
// opts.harsh (0~1): 출발 자세 외란 크기 배율 (단계 내부 혹독도 상승 커리큘럼용. 검증·졸업 시험은 항상 1)
// 변형 도시 (MetaDrive의 절차적 지도 생성 아이디어를 현재 2루프 도로망에 맞게 축소 적용)
//  루프 A·B의 폭·높이·코너 반경·S자 범프를 시드로 바꿔 '학습에 쓰지 않은 도시 도로'를 만든다. 교차로 4개 구조는 유지
const _cities = new Map();
export function cityVariant(seed) {
  if (_cities.has(seed)) return _cities.get(seed);
  const r = new RNG((seed * 2246822519) >>> 0 || 3);
  let A, B;
  for (let t = 0; t < 200; t++) {
    A = { halfW: r.range(125, 180), halfH: r.range(48, 72), radius: r.range(22, 36) };
    B = { halfW: r.range(36, 64), halfH: r.range(110, 160), radius: r.range(22, 36) };
    if (B.halfH >= A.halfH + B.radius + 30 && A.halfW >= B.halfW + A.radius + 50) break;   // 교차로가 두 루프의 직선 구간에 생기도록
  }
  const net = new RoadNetwork({ loopA: A, loopB: B, wiggle: r.range(-7, 7), variant: seed });
  if (_cities.size > 64) _cities.clear();
  _cities.set(seed, net);
  return net;
}

export function makeStageWorld(stage, seed, mk = {}) {
  const harsh = mk.harsh ?? 1;
  const S = STAGES[stage];
  const ctl = { ev: null };
  const opts = S.world === 'track'
    ? { network: getTrack(seed, S.trackLanes ?? CONFIG.road.lanesPerDirection), npcCount: 0, pedCount: 0, hazards: false }
    : { network: mk.network, npcCount: S.npcCount, pedCount: S.pedCount, broken: S.broken, dart: S.dart, lightTiming: S.lightTiming, controlOverride: S.events ? (w, dt) => stageEvents(w, dt, S, ctl) : null };
  const world = new World(seed, opts);
  world.npcController = null;
  const ego = world.ego, r = world.rng, sp = S.spawn;
  const lat = r.range(-sp.lat, sp.lat) * harsh, speed = r.range(sp.speed[0], sp.speed[1]);
  let headingErr = r.range(-sp.headingDeg, sp.headingDeg) * DEG * harsh;
  // 물리적으로 회복 불가능한 출발 제외: 오프셋과 같은 바깥쪽을 향한 헤딩은 ±6°까지만
  //  (−0.45m + 바깥 15° @ 9.5m/s → 0.1초 만에 0.75m 초과: 조향 속도 한계상 누구도 회복 불가 — 전문가로 확인)
  if (lat * headingErr > 0) headingErr *= Math.min(1, sp.outwardDeg / sp.headingDeg);
  let placed = false;
  const net = world.network, nL = net.lanes ?? CONFIG.road.lanesPerDirection;
  const pickLane = () => (S.innerLane !== undefined ? (r.chance(S.innerLane) ? 0 : nL - 1) : r.int(nL));
  const freeAt = (p, R = 15) => !world.cars.some((o) => o !== ego && o.alive && Math.hypot(o.x - p.x, o.z - p.z) < R);
  world.scn = { kind: 'random' };
  if (S.world === 'city' && S.curveApproach && r.chance(S.curveApproach)) {
    // 급커브 직후 교차로: 정지선 30~150m 전 구간에서 곡률 반경 < 50m인 지점(커브 안)에서 출발
    for (let t = 0; t < 30 && !placed; t++) {
      const pathId = r.int(net.paths.length), path = net.paths[pathId], dir = r.chance(0.5) ? 1 : -1;
      if (!path.intersections.length) continue;
      const it = path.intersections[r.int(path.intersections.length)], stopS = net.stopLineS(path, it.s, dir);
      for (let back = 40; back < 150; back += 5) {
        const s0 = path.wrapS(stopS - dir * back);
        if (Math.abs(path.curvatureAt(s0)) < 1 / 50) continue;
        const lane = pickLane(), p = path.pointAt(s0, net.laneOffset(dir, lane));
        if (net.nearIntersection(p.x, p.z, 22) || !freeAt(p)) continue;
        placeCar(world, ego, { pathId, dir, lane, s: s0, lat, headingErr, speed });
        placed = true; world.scn = { kind: 'curveApproach', toStop: back }; break;
      }
    }
  }
  if (!placed && S.stopLineSpawn && r.chance(S.stopLineSpawn)) {
    // 신호 교차로 정지선 전방 출발 (2단계 25~45m)
    const [d0, d1] = S.stopLineDist || [30, 50];
    for (let t = 0; t < 20 && !placed; t++) {
      const pathId = r.int(net.paths.length), path = net.paths[pathId], dir = r.chance(0.5) ? 1 : -1;
      if (!path.intersections.length) continue;
      const it = path.intersections[r.int(path.intersections.length)];
      const D = r.range(d0, d1), stopS = net.stopLineS(path, it.s, dir), s0 = path.wrapS(stopS - dir * D);
      const lane = pickLane();
      const p = path.pointAt(s0, net.laneOffset(dir, lane));
      if (net.nearIntersection(p.x, p.z, 22) || !freeAt(p)) continue;
      placeCar(world, ego, { pathId, dir, lane, s: s0, lat, headingErr, speed });
      placed = true; world.scn = { kind: 'stopLine', toStop: D };
      // 딜레마 존 함정: 정지선 도달 예상 0.3~2.5초 전에 초록 → 황색(1.5초) → 적색
      if (S.dilemma && r.chance(S.dilemma)) {
        const tArrive = D / Math.max(1, speed), tYellow = Math.max(0.2, tArrive - r.range(0.3, 2.5));
        world.lights.setLocal(it.inter.id, pathId, world.lights.L.green - tYellow);
        world.scn = { kind: 'dilemma', toStop: D, yellowIn: tYellow };
      }
    }
  }
  if (!placed && S.world === 'city' && S.innerLane !== undefined) {
    // 일반 출발도 안쪽 차선 비율 적용
    for (let t = 0; t < 40 && !placed; t++) {
      const pathId = r.int(net.paths.length), path = net.paths[pathId], dir = r.chance(0.5) ? 1 : -1, lane = pickLane(), s0 = r.range(0, path.length);
      const p = path.pointAt(s0, net.laneOffset(dir, lane));
      if (net.nearIntersection(p.x, p.z, 22) || !freeAt(p, 25)) continue;
      placeCar(world, ego, { pathId, dir, lane, s: s0, lat, headingErr, speed });
      placed = true;
    }
  }
  if (!placed && S.world === 'track' && mk.train && sp.trainInnerLane !== undefined) {
    // 학습 시나리오: 안쪽 차선(lane 0) 출발 비율 강제
    const net = world.network, path = net.paths[0], dir = r.chance(0.5) ? 1 : -1;
    const lane = r.chance(sp.trainInnerLane) ? 0 : (net.lanes ?? CONFIG.road.lanesPerDirection) - 1;
    placeCar(world, ego, { pathId: 0, dir, lane, s: r.range(0, path.length), lat, headingErr, speed });
    placed = true;
  }
  if (!placed) world.spawnCar(ego, { offset: lat, headingErr, speed });
  if (S.randomizeDynamics) ego.dyn = { grip: r.range(0.7, 1.0), steerGain: r.range(0.9, 1.1), accelGain: r.range(0.85, 1.1) };
  if (S.visualDR) { const V = S.visualDR; world.visual = { b: 1 + r.range(-V.brightness, V.brightness), c: 1 + r.range(-V.contrast, V.contrast), noise: V.pixelNoise, seed: (seed * 2246822519) >>> 0 }; }
  if (S.laneObstacle && S.world === 'city' && r.chance(S.laneObstacle) && !net.isConnector(ego.route.path)) {
    // 정적 장애물 차로 점유: 자차 차로 전방 50~90m에 비상등 켠 고장 차량
    const path = net.paths[ego.route.path], dir = ego.route.dir, lane = ego.route.lane;
    for (let t = 0; t < 8; t++) {
      const sO = path.wrapS(ego.s + dir * r.range(50, 90)), off = net.laneOffset(dir, lane), p = path.pointAt(sO, off);
      // 교차로 45m 이내에는 두지 않음: 회전 차선을 막으면 비켜 간 뒤 회전 차선으로 돌아올 거리가 없어 누구도 회전할 수 없음 (전문가 확인)
      if (net.nearIntersection(p.x, p.z, 45)) continue;
      const car = createVehicle('npc', { style: 'normal', cruise: 0 });
      Object.assign(car, { x: p.x, z: p.z, h: dir > 0 ? p.heading : p.heading + Math.PI, v: 0, broken: true, blinker: 2, life: 120, route: { path: path.id, dir, lane }, refOffset: off, controls: { steer: 0, throttle: 0, brake: 1 }, driver: 'broken' });
      world.updateProjection(car); world.cars.push(car);
      world.scn.obstacle = true; break;
    }
  }
  ctl.ev = { t: 0, brakeCd: r.range(4, 9), cutCd: r.range(5, 10), accidentAt: r.range(3, 10), accidentDone: false, gridDone: new Set(), forced: new Map() };
  return { world, ego, stage: S };
}

// ---------------------------------------------------- 3·4단계 이벤트 ----
function aheadInLane(world, ego, car, lane) {
  if (car.route.path !== ego.route.path || car.route.dir !== ego.route.dir) return null;
  if (lane !== undefined && car.route.lane !== lane) return null;
  return world.network.paths[ego.route.path].ds(ego.s, car.s, ego.route.dir);
}
function stageEvents(world, dt, S, ctl) {
  const ev = ctl.ev, ego = world.ego, E = S.events, r = world.rng, net = world.network;
  if (!ev || !ego.alive || net.isConnector(ego.route.path)) { applyForced(world, ev, dt); return; }
  ev.t += dt; ev.brakeCd -= dt; ev.cutCd -= dt;
  const egoLane = ego.route.lane;
  // 앞차 예고 없는 급정거 (1.5~3초 풀브레이크)
  if (E.suddenBrake && ev.brakeCd <= 0) {
    const lead = world.cars.find((c) => c.kind === 'npc' && c.alive && !c.broken && (() => { const a = aheadInLane(world, ego, c, egoLane); return a !== null && a > 10 && a < 35; })());
    if (lead) { ev.forced.set(lead.id, { t: r.range(1.5, 3), brake: true }); ev.brakeCd = r.range(6, 12); world.events.push({ type: 'hazard', kind: 'suddenBrake', car: lead }); }
    else ev.brakeCd = 1;
  }
  // 인접 차로 기습 끼어들기 (간격 확인 없이 즉시 차로 변경)
  if (E.cutIn && ev.cutCd <= 0) {
    const nL = CONFIG.road.lanesPerDirection;
    const cand = world.cars.find((c) => c.kind === 'npc' && c.alive && !c.broken && c.route.lane !== egoLane && Math.abs(c.route.lane - egoLane) === 1 && c.lcDir === 0 && (() => { const a = aheadInLane(world, ego, c); return a !== null && a > 4 && a < 14; })());
    if (cand && egoLane >= 0 && egoLane < nL) {
      cand.lcDir = Math.sign(egoLane - cand.route.lane); cand.route.lane = egoLane; cand.lcPending = null; cand.plan = null;
      ev.cutCd = r.range(7, 14); world.events.push({ type: 'hazard', kind: 'cutIn', car: cand });
    } else ev.cutCd = 1;
  }
  // 다중 추돌 사고: 자차 차로 전방 60~90m에 고장 차량 2~3대가 비스듬히 정차 (옆 차로는 열림)
  if (E.accident && !ev.accidentDone && ev.t > ev.accidentAt) {
    const path = net.paths[ego.route.path], dir = ego.route.dir, s0 = path.wrapS(ego.s + dir * r.range(60, 90));
    const pt = pendingTurn(world, ego);
    const p0 = path.pointAt(s0);
    if (!net.nearIntersection(p0.x, p0.z, 35) && !(pt && pt.toStart < 110)) {
      const n = 2 + r.int(2);
      for (let i = 0; i < n; i++) {
        const s = path.wrapS(s0 + dir * i * 5.5), off = net.laneOffset(dir, egoLane) + dir * r.range(-0.4, 0.4);
        const p = path.pointAt(s, off);
        const car = createVehicle('npc', { style: 'normal', cruise: 0 });
        Object.assign(car, { x: p.x, z: p.z, h: (dir > 0 ? p.heading : p.heading + Math.PI) + r.range(-0.5, 0.5), v: 0, broken: true, blinker: 2, life: 60, route: { path: path.id, dir, lane: egoLane }, refOffset: off, controls: { steer: 0, throttle: 0, brake: 1 }, driver: 'broken' });
        world.updateProjection(car); world.cars.push(car);
      }
      world.events.push({ type: 'hazard', kind: 'accident' });
    }
    ev.accidentDone = true;
  }
  // 꼬리물기로 막힌 교차로: 다음 교차로 접근(60~90m) 시 교차 도로 차량 1~2대가 교차로 안에 4~8초 멈춤
  if (E.gridlock) {
    const path = net.paths[ego.route.path];
    for (const { s, inter } of path.intersections) {
      const a = path.ds(ego.s, s, ego.route.dir);
      if (a < 60 || a > 90 || ev.gridDone.has(inter.id)) continue;
      ev.gridDone.add(inter.id);
      if (!r.chance(0.6)) continue;
      const other = net.paths[1 - path.id], n = 1 + r.int(2);
      for (let i = 0; i < n; i++) {
        const dir = r.chance(0.5) ? 1 : -1, lane = r.int(CONFIG.road.lanesPerDirection);
        const so = other.wrapS(inter.s[other.id] + dir * r.range(-3, 3)), off = net.laneOffset(dir, lane);
        const p = other.pointAt(so, off);
        const car = createVehicle('npc', { style: 'normal', cruise: 0 });
        Object.assign(car, { x: p.x, z: p.z, h: dir > 0 ? p.heading : p.heading + Math.PI, v: 0, broken: true, blinker: 0, life: r.range(4, 8), route: { path: other.id, dir, lane }, refOffset: off, controls: { steer: 0, throttle: 0, brake: 1 }, driver: 'gridlock' });
        world.updateProjection(car); world.cars.push(car);
      }
      world.events.push({ type: 'hazard', kind: 'gridlock', inter });
    }
    // 꼬리물기 차량은 수명이 다하면 빠져나감
    for (let i = world.cars.length - 1; i >= 0; i--) { const c = world.cars[i]; if (c.driver === 'gridlock' && (c.life -= dt) <= 0) world.cars.splice(i, 1); }
  }
  applyForced(world, ev, dt);
}
function applyForced(world, ev, dt) {
  if (!ev) return;
  for (const [id, f] of ev.forced) {
    const c = world.cars.find((x) => x.id === id);
    if (!c || !c.alive || (f.t -= dt) <= 0) { ev.forced.delete(id); continue; }
    if (f.brake) c.controls = { steer: c.controls.steer, throttle: 0, brake: 1 };
  }
}
