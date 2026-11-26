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
    id: 1, name: '1단계 · 극악 코스 차선·코너링', inputs: ['ranging', 'speed', 'delta'], camera: false, world: 'track',
    episodeSeconds: 60, lidarNoise: 0.005, randomizeDynamics: true,
    // trainInnerLane: 학습 시나리오의 안쪽 차선(중앙선 쪽) 출발 비율 — 바깥 연석만 따라가는 편법 차단 (검증·시험은 차선 무작위 그대로)
    spawn: { lat: 0.45, headingDeg: 15, outwardDeg: 6, speed: [9, 12], trainInnerLane: 0.7 },
    grade: { ...BASE_GRADE },
    // 학습 시나리오 채점 엄격도 커리큘럼의 출발점 (엄격도 0). 엄격 기준에서 시작하면 모든 개체가 2~3초 안에 죽어 ES가 출발하지 못함 (실측)
    relaxedGrade: { departM: 1.3, departSec: 1.0, laneSigma: 0.8 },
    // 졸업: 처음 보는 검증 시드 8개 평균
    graduation: { laneErrCm: 25, departures: 0, corr: -0.7, dist: 500 },
  },
  2: {
    id: 2, name: '2단계 · 신호등·교차로 회전·정적 장애물', inputs: ['ranging', 'speed', 'delta', 'nav', 'camera', 'tele'], camera: true, world: 'city',
    episodeSeconds: 60, npcCount: 0, pedCount: undefined, broken: true, dart: false, turns: true, stopLineSpawn: 0.5,
    spawn: { lat: 0.3, headingDeg: 6, outwardDeg: 4, speed: [8, 11] }, randomizeDynamics: true,
    // 차선 변경(장애물 회피·회전 차선 진입)이 가능하도록 이탈 지속 허용 2초, 저속 판정은 '전문가라면 달렸을 상황'에서만
    grade: { ...BASE_GRADE, departSec: 2.0, stallNeedsGo: true, minSpeed: 0.5, minSpeedSec: 3, overtakeSec: 6, overtakeLook: 35 },
    graduation: { laneErrCm: 35, dist: 400, redRunPerKm: 0, turnOkRate: 0.8 },
  },
  3: {
    id: 3, name: '3단계 · 러시아워 (급정거·끼어들기)', inputs: ['ranging', 'speed', 'nav', 'camera', 'tele', 'delta'], camera: true, world: 'city',
    episodeSeconds: 60, npcCount: 20, broken: true, dart: true, turns: true, stopLineSpawn: 0.3, events: { suddenBrake: true, cutIn: true },
    spawn: { lat: 0.3, headingDeg: 6, outwardDeg: 4, speed: [8, 11] }, randomizeDynamics: true,
    grade: { ...BASE_GRADE, departSec: 2.0, stallNeedsGo: true, minSpeed: 0.5, minSpeedSec: 3, overtakeSec: 6, overtakeLook: 35 },
    graduation: { collisionsPerKm: 0.5, dist: 400 },
  },
  4: {
    id: 4, name: '4단계 · 지옥 모드 (사고 차로 폐쇄·꼬인 교차로)', inputs: ['ranging', 'speed', 'nav', 'camera', 'tele', 'delta'], camera: true, world: 'city',
    episodeSeconds: 75, npcCount: 20, broken: true, dart: true, turns: true, stopLineSpawn: 0.3, events: { suddenBrake: true, cutIn: true, accident: true, gridlock: true },
    spawn: { lat: 0.3, headingDeg: 6, outwardDeg: 4, speed: [8, 11] }, randomizeDynamics: true,
    grade: { ...BASE_GRADE, departSec: 2.0, stallNeedsGo: true, minSpeed: 0.5, minSpeedSec: 3, overtakeSec: 6, overtakeLook: 35 },
    graduation: null,
  },
};
export const MAX_STAGE = 4;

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
export function buildTrackNetwork(seed, lanes = CONFIG.road.lanesPerDirection) {
  const net = Object.create(RoadNetwork.prototype);
  net.paths = [buildTrackPath(seed)];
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
export function getTrack(seed, lanes = CONFIG.road.lanesPerDirection) {
  const key = `${seed}:${lanes}`;
  if (!trackCache.has(key)) {
    if (trackCache.size > 24) trackCache.delete(trackCache.keys().next().value);
    trackCache.set(key, buildTrackNetwork(seed, lanes));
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
export function makeStageWorld(stage, seed, mk = {}) {
  const harsh = mk.harsh ?? 1;
  const S = STAGES[stage];
  const ctl = { ev: null };
  const opts = S.world === 'track'
    ? { network: getTrack(seed, S.trackLanes ?? CONFIG.road.lanesPerDirection), npcCount: 0, pedCount: 0, hazards: false }
    : { npcCount: S.npcCount, pedCount: S.pedCount, broken: S.broken, dart: S.dart, controlOverride: S.events ? (w, dt) => stageEvents(w, dt, S, ctl) : null };
  const world = new World(seed, opts);
  world.npcController = null;
  const ego = world.ego, r = world.rng, sp = S.spawn;
  const lat = r.range(-sp.lat, sp.lat) * harsh, speed = r.range(sp.speed[0], sp.speed[1]);
  let headingErr = r.range(-sp.headingDeg, sp.headingDeg) * DEG * harsh;
  // 물리적으로 회복 불가능한 출발 제외: 오프셋과 같은 바깥쪽을 향한 헤딩은 ±6°까지만
  //  (−0.45m + 바깥 15° @ 9.5m/s → 0.1초 만에 0.75m 초과: 조향 속도 한계상 누구도 회복 불가 — 전문가로 확인)
  if (lat * headingErr > 0) headingErr *= Math.min(1, sp.outwardDeg / sp.headingDeg);
  let placed = false;
  if (S.stopLineSpawn && r.chance(S.stopLineSpawn)) {
    // 신호 교차로 정지선 30~50m 전방 출발
    const net = world.network;
    for (let t = 0; t < 20 && !placed; t++) {
      const pathId = r.int(net.paths.length), path = net.paths[pathId], dir = r.chance(0.5) ? 1 : -1;
      if (!path.intersections.length) continue;
      const it = path.intersections[r.int(path.intersections.length)];
      const stopS = net.stopLineS(path, it.s, dir), s = path.wrapS(stopS - dir * r.range(30, 50));
      const lane = r.int(CONFIG.road.lanesPerDirection);
      const p = path.pointAt(s, net.laneOffset(dir, lane));
      if (net.nearIntersection(p.x, p.z, 22)) continue;
      if (world.cars.some((o) => o !== ego && o.alive && Math.hypot(o.x - p.x, o.z - p.z) < 15)) continue;
      placeCar(world, ego, { pathId, dir, lane, s, lat, headingErr, speed });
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
