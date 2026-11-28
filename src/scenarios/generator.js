// ============================================================================
//  시나리오 생성기 (JSON 명세 → 월드)
//  설계 참고: ika RWTH Aachen 'simple-scenario'(MIT)의 JSON 중심 시나리오 구조와 주변 차량 개루프 프로파일
//   - 일정 가속 프로파일: a_delay 뒤 a0 (simple_scenario/vehicle.py _get_full_acceleration_vector)
//   - 차선 변경: 시작·끝 횡속도·횡가속 0인 5차 다항식 횡변위 (vehicle.py _generate_lc_trajectory)
//   위 두 가지는 코드를 옮기지 않고 같은 수식으로 독립 구현했다. 실제 차량 운동은 이 시뮬레이터의 물리로 계산된다.
//
//  명세 형식 (모든 값은 JSON 직렬화 가능):
//   { version, id, type, seed, difficulty, duration,
//     world: { kind: 'track'|'city', lanes, minR, citySeed|null, npcCount, pedCount },
//     ego: { placement: 'random'|'beforeStop', toStop, lane, speed, lat, headingDeg },
//     signal: null | { atArrival: 'green'|'red', margin },
//     nav: { turn: null|'left'|'right' },
//     actors: [{ id, kind:'vehicle', ds, laneRel: 0|±1, v0, a0, aDelay, lc: null|{ toLaneRel, delay, duration } }],
//     pedestrians: [{ trigger: m, speed }],
//     sensor: { lidarNoise, reflNoise, roadGain } }
//  지원하지 않는 파라미터: 차선 폭(전역 3.5m 고정), 교차로 각도(도로망 구조상 90° 고정) — 명세에 넣으면 오류
// ============================================================================
import { CONFIG } from '../config.js';
import { World } from '../world/world.js';
import { Navigator } from '../agents/navigator.js';
import { accelToPedals } from '../agents/expert.js';
import { createVehicle } from '../world/vehicle.js';
import { RNG, clamp } from '../util/math.js';
import { getTrack, cityVariant, placeCar } from '../ai/scenarios.js';
import { sampleAt } from './importTrajectories.js';
import { wrapAngle } from '../util/math.js';

export const SCENARIO_VERSION = 1;
const DEG = Math.PI / 180;
const lerp = (a, b, t) => a + (b - a) * t;

// 유형별 난이도 0(쉬움)~1(어려움) 파라미터. [쉬움 값, 어려움 값]
export const SCENARIO_TYPES = {
  lane_keep:      { name: '직선 차선 유지', world: 'track', minR: [140, 80], lanes: 2, speed: [7, 11], lat: [0.05, 0.35], heading: [1, 6] },
  curve:          { name: '곡선 도로', world: 'track', minR: [70, 28], lanes: 2, speed: [6, 10], lat: [0.05, 0.3], heading: [1, 5] },
  green_intersection: { name: '녹색 신호 교차로 진입', world: 'city', toStop: [60, 25], speed: [7, 11], signal: 'green', npc: [0, 10] },
  red_stop:       { name: '적색 신호 정지', world: 'city', toStop: [60, 22], speed: [7, 12], signal: 'red', npc: [0, 6] },
  left_turn:      { name: '좌회전', world: 'city', toStop: [140, 85], speed: [7, 10], turn: 'left', signal: 'green', npc: [0, 8] },
  right_turn:     { name: '우회전', world: 'city', toStop: [140, 85], speed: [7, 10], turn: 'right', signal: 'green', npc: [0, 8] },
  crosswalk:      { name: '횡단보도 통과', world: 'city', toStop: [45, 20], speed: [7, 11], signal: 'green', ped: [0, 6] },
  lead_hard_brake:{ name: '선행 차량 급정거', world: 'city', speed: [8, 11], gap: [30, 14], decel: [-3, -7.5], delay: [3, 1.2] },
  cut_in:         { name: '끼어들기(Cut-in)', world: 'city', speed: [8, 11], gap: [25, 9], lcDur: [3.5, 1.4], delay: [3, 1], dv: [0, -3] },
  ped_dart:       { name: '보행자 돌발 횡단', world: 'city', toStop: [70, 45], speed: [7, 11], signal: 'green', trigger: [40, 18], pedSpeed: [1.2, 2.6] },
  narrow_road:    { name: '좁은 도로(방향당 1차선)·급곡선', world: 'track', minR: [60, 24], lanes: 1, speed: [6, 9], lat: [0.05, 0.25], heading: [1, 4] },
  sensor_noise:   { name: '센서 노이즈', world: 'city', toStop: [60, 30], speed: [7, 10], signal: 'green', lidarNoise: [0.01, 0.04], reflNoise: [0.05, 0.12], roadGain: [0.15, 0.35] },
};
export const TYPE_IDS = Object.keys(SCENARIO_TYPES);

function typeHash(type) { let h = 2166136261; for (const ch of type) h = Math.imul(h ^ ch.charCodeAt(0), 16777619); return h >>> 0; }

// 같은 (type, seed, difficulty) → 같은 명세 (순수 함수)
export function generateScenario(type, seed, difficulty = 0.5, opts = {}) {
  const T = SCENARIO_TYPES[type];
  if (!T) throw new Error(`알 수 없는 시나리오 유형: ${type}`);
  const d = clamp(difficulty, 0, 1), r = new RNG((typeHash(type) ^ Math.imul(seed, 2654435761) ^ Math.round(d * 1000)) >>> 0 || 7);
  const P = (k) => lerp(T[k][0], T[k][1], d) * r.range(0.9, 1.1);   // 난이도 보간 + ±10% 시드 지터
  const spec = {
    version: SCENARIO_VERSION, id: `${type}-${seed}-d${Math.round(d * 100)}`, type, seed, difficulty: +d.toFixed(3), duration: opts.duration ?? 40,
    world: { kind: T.world, lanes: T.lanes ?? 2, minR: null, citySeed: opts.citySeed ?? null, npcCount: 0, pedCount: 0 },
    ego: { placement: 'random', toStop: null, lane: r.int(2), speed: +P('speed').toFixed(2), lat: 0, headingDeg: 0 },
    signal: null, nav: { turn: null }, actors: [], pedestrians: [],
    sensor: { lidarNoise: 0.005, reflNoise: 0.03, roadGain: +r.range(0.85, 1.15).toFixed(3) },
  };
  if (T.world === 'track') {
    spec.world.minR = Math.round(P('minR')); spec.world.lanes = T.lanes;
    spec.ego.lane = r.int(T.lanes); spec.ego.lat = +(r.range(-1, 1) * P('lat')).toFixed(3); spec.ego.headingDeg = +(r.range(-1, 1) * P('heading')).toFixed(2);
    spec.duration = opts.duration ?? 45;
  } else {
    if (T.toStop) { spec.ego.placement = 'beforeStop'; spec.ego.toStop = Math.round(P('toStop')); }
    if (T.signal) spec.signal = { atArrival: T.signal, margin: +r.range(2, 6).toFixed(2) };
    if (T.turn) { spec.nav.turn = T.turn; spec.ego.lane = T.turn === 'left' ? 0 : 1; }
    if (T.npc) spec.world.npcCount = Math.round(P('npc'));
    if (T.ped) spec.world.pedCount = Math.round(P('ped'));
  }
  if (type === 'lead_hard_brake') {
    spec.actors.push({ id: 'lead', kind: 'vehicle', ds: +P('gap').toFixed(1), laneRel: 0, v0: spec.ego.speed, a0: +P('decel').toFixed(2), aDelay: +P('delay').toFixed(2), lc: null });
  }
  if (type === 'cut_in') {
    const side = r.chance(0.5) ? 1 : -1;
    spec.actors.push({ id: 'cutter', kind: 'vehicle', ds: +P('gap').toFixed(1), laneRel: side, v0: +(spec.ego.speed + P('dv')).toFixed(2), a0: 0, aDelay: 0, lc: { toLaneRel: 0, delay: +P('delay').toFixed(2), duration: +P('lcDur').toFixed(2) } });
  }
  if (type === 'ped_dart') spec.pedestrians.push({ trigger: Math.round(P('trigger')), speed: +P('pedSpeed').toFixed(2) });
  if (type === 'sensor_noise') Object.assign(spec.sensor, { lidarNoise: +P('lidarNoise').toFixed(4), reflNoise: +P('reflNoise').toFixed(3), roadGain: +(1 + (r.chance(0.5) ? 1 : -1) * P('roadGain')).toFixed(3) });
  return spec;
}

export function validateSpec(spec) {
  const err = [];
  if (!spec || spec.version !== SCENARIO_VERSION) err.push(`version은 ${SCENARIO_VERSION}이어야 합니다`);
  if (!SCENARIO_TYPES[spec.type] && spec.type !== 'imported') err.push(`알 수 없는 type: ${spec.type}`);
  if (!['track', 'city'].includes(spec.world?.kind)) err.push('world.kind는 track 또는 city');
  if (spec.world?.laneWidth !== undefined) err.push('차선 폭(world.laneWidth)은 지원하지 않습니다 (전역 3.5m 고정)');
  if (spec.world?.intersectionAngle !== undefined) err.push('교차로 각도(world.intersectionAngle)는 지원하지 않습니다 (90° 고정)');
  if (!(spec.duration > 0 && spec.duration <= 300)) err.push('duration은 0~300초');
  return err;
}

// 5차 다항식 정규화 횡변위: s(0)=0, s(1)=1, s'(0)=s'(1)=0, s''(0)=s''(1)=0
export const quintic = (u) => { const t = clamp(u, 0, 1); return t * t * t * (10 - 15 * t + 6 * t * t); };

// 명세 → { world, nav } (월드 난수는 시드 고정)
export function buildScenarioWorld(spec) {
  const errs = validateSpec(spec);
  if (errs.length) throw new Error('시나리오 명세 오류: ' + errs.join(' · '));
  const W = spec.world, seed = spec.seed;
  const ctl = { actors: [], peds: spec.pedestrians.map((p) => ({ ...p, done: false })), t: 0 };
  let world, net;
  if (W.kind === 'track') {
    net = getTrack(seed, W.lanes, W.minR);
    world = new World(seed, { network: net, npcCount: 0, pedCount: 0, hazards: false, controlOverride: (w, dt) => scriptStep(w, dt, ctl) });
  } else {
    world = new World(seed, { network: W.citySeed !== null ? cityVariant(W.citySeed) : undefined, npcCount: W.npcCount, pedCount: W.pedCount, broken: false, dart: false, controlOverride: (w, dt) => scriptStep(w, dt, ctl) });
    net = world.network;
  }
  world.npcController = null; world.hazards.dartCooldown = 1e9;   // 돌발 이벤트는 명세가 지정한 것만
  const r = new RNG((seed * 40503 + 11) >>> 0 || 5), ego = world.ego, E = spec.ego;
  const free = (p, R) => !world.cars.some((o) => o !== ego && o.alive && Math.hypot(o.x - p.x, o.z - p.z) < R);
  let placed = null;
  if (E.placement === 'pose') {
    // 외부 궤적의 자차 초기 자세 → 가장 가까운 경로·방향·차선에 투영해 배치
    let best = null;
    for (const P of net.paths) { const pr = P.project(E.pose.x, E.pose.z, -1, 30); if (!best || Math.abs(pr.d) < Math.abs(best.pr.d)) best = { P, pr }; }
    const pt = best.P.pointAt(best.pr.s), dir = Math.cos(wrapAngle(E.pose.h - pt.heading)) >= 0 ? 1 : -1;
    const nL = CONFIG.road.lanesPerDirection, lane = clamp(Math.floor((best.pr.d * dir) / CONFIG.road.laneWidth), 0, nL - 1);
    const tg = dir > 0 ? pt.heading : pt.heading + Math.PI;
    placed = { pathId: best.P.id, dir, lane, s: best.pr.s };
    E.lat = +(best.pr.d - net.laneOffset(dir, lane)) * dir; E.headingDeg = (wrapAngle(E.pose.h - tg) * 180) / Math.PI; E.speed = E.pose.v;
  } else if (W.kind === 'track') {
    const path = net.paths[0];
    for (let t = 0; t < 60 && !placed; t++) {
      const dir = r.chance(0.5) ? 1 : -1, s0 = r.range(0, path.length), p = path.pointAt(s0, net.laneOffset(dir, E.lane));
      if (!free(p, 25) && t < 59) continue;
      placed = { pathId: 0, dir, lane: E.lane, s: s0 };
    }
  } else if (E.placement === 'beforeStop') {
    for (let t = 0; t < 80 && !placed; t++) {
      const pathId = r.int(net.paths.length), path = net.paths[pathId], dir = r.chance(0.5) ? 1 : -1;
      const it = path.intersections[r.int(path.intersections.length)], stopS = net.stopLineS(path, it.s, dir), s0 = path.wrapS(stopS - dir * E.toStop);
      const p = path.pointAt(s0, net.laneOffset(dir, E.lane));
      if (net.nearIntersection(p.x, p.z, 22) || !free(p, 20)) continue;
      // 정지선까지 다른 교차로가 끼어 있지 않을 것
      if (path.intersections.some((o) => o !== it && path.ds(s0, o.s, dir) > 0 && path.ds(s0, o.s, dir) < E.toStop)) continue;
      placed = { pathId, dir, lane: E.lane, s: s0, inter: it };
    }
  } else {
    for (let t = 0; t < 80 && !placed; t++) {
      const pathId = r.int(net.paths.length), path = net.paths[pathId], dir = r.chance(0.5) ? 1 : -1, s0 = r.range(0, path.length);
      const p = path.pointAt(s0, net.laneOffset(dir, E.lane));
      // 주변 차량 시나리오: 앞쪽 80m 안에 교차로가 없을 것 (교차로 효과와 섞이지 않게)
      if (net.nearIntersection(p.x, p.z, 30) || !free(p, 25)) continue;
      if (spec.actors.length && path.intersections.some((o) => { const a = path.ds(s0, o.s, dir); return a > -20 && a < 90; })) continue;
      placed = { pathId, dir, lane: E.lane, s: s0 };
    }
  }
  if (!placed) throw new Error(`시나리오 ${spec.id}: 자차를 배치할 위치를 찾지 못했습니다`);
  placeCar(world, ego, { ...placed, lat: E.lat, headingErr: E.headingDeg * DEG, speed: E.speed });
  ego.dyn = { grip: r.range(0.75, 1.0), steerGain: r.range(0.9, 1.1), accelGain: r.range(0.85, 1.1) };

  // 신호: 자차가 정지선에 도착하는 예상 시각에 지정 상태가 되도록 위상 설정
  if (spec.signal && placed.inter) {
    const L = world.lights.L, tA = E.toStop / Math.max(1, E.speed), m = spec.signal.margin;
    const target = spec.signal.atArrival === 'green' ? Math.min(L.green - 1, m + tA * 0.2) : L.green + L.yellow + Math.min(m, L.allRed + L.green - 6);
    world.lights.setLocal(placed.inter.inter.id, placed.pathId, target - tA);
  }
  // 주변 차량 (자차 기준 상대 배치)
  const path = W.kind === 'track' ? net.paths[0] : net.paths[placed.pathId], nL = W.kind === 'track' ? W.lanes : CONFIG.road.lanesPerDirection;
  for (const A of spec.actors) {
    const lane = clamp(placed.lane + A.laneRel, 0, nL - 1);
    if (A.laneRel !== 0 && lane === placed.lane) {
      // 옆 차선이 없는 쪽이면 반대쪽 차선 사용
      A.laneRel = -A.laneRel;
    }
    const ln = clamp(placed.lane + A.laneRel, 0, nL - 1);
    const car = createVehicle('npc', { style: 'normal', cruise: A.v0, headway: 1.2, minGap: 2.5 });
    world.cars.push(car);
    placeCar(world, car, { pathId: placed.pathId, dir: placed.dir, lane: ln, s: path.wrapS(placed.s + placed.dir * A.ds), speed: A.v0 });
    car.scripted = true; car.cruise = A.v0; car.plan = null;
    ctl.actors.push({ spec: A, car, lane0: ln, laneT: clamp(placed.lane + (A.lc ? A.lc.toLaneRel : 0), 0, nL - 1), dir: placed.dir, lcStarted: false });
  }
  // 외부 궤적 재생 (차량: kind 'replay' — NPC 제어·리스폰 없음 / 보행자: 횡단 상태로 표시해 다른 차량이 인식)
  for (const A of spec.replay || []) {
    if (A.kind === 'pedestrian') {
      const ped = { id: 30000 + world.peds.length, replay: null, state: 'cross', d: 0, x: 1e5, z: 1e5, vx: 0, vz: 0, phase: 0, cw: -1, imported: A.name };
      ped.replay = (t) => { const q = sampleAt(A, t); if (!q) { ped.x = ped.z = 1e5; ped.vx = ped.vz = 0; ped.sensorHidden = true; return; } ped.vx = q.v * Math.cos(q.h); ped.vz = q.v * Math.sin(q.h); ped.x = q.x; ped.z = q.z; ped.phase += 0.3; ped.sensorHidden = !q.detected; };
      ped.replay(0); world.peds.push(ped);
    } else {
      const car = createVehicle('npc', { style: 'normal', cruise: 0 });
      car.kind = 'replay'; car.imported = A.name; car.hl = A.length / 2; car.hw = A.width / 2;
      car.route = { path: 0, dir: 1, lane: 0 }; car.controls = { steer: 0, throttle: 0, brake: 0 }; car.driver = 'replay';
      car.replay = (t) => {
        const q = sampleAt(A, t);
        if (!q) { car.alive = false; car.x = car.z = 1e5; car.v = 0; return; }
        car.alive = true; car.x = q.x; car.z = q.z; car.h = q.h; car.v = q.v; car.sensorHidden = !q.detected;
        let best = null; for (const P of net.paths) { const pr = P.project(q.x, q.z, -1, 30); if (!best || Math.abs(pr.d) < Math.abs(best.pr.d)) best = { P, pr }; }
        const pt = best.P.pointAt(best.pr.s), dir = Math.cos(wrapAngle(q.h - pt.heading)) >= 0 ? 1 : -1;
        car.route = { path: best.P.id, dir, lane: clamp(Math.floor((best.pr.d * dir) / CONFIG.road.laneWidth), 0, CONFIG.road.lanesPerDirection - 1) };
        car.s = best.pr.s; car.d = best.pr.d; car.idx = best.pr.idx; car.refOffset = net.laneOffset(dir, car.route.lane);
      };
      car.replay(0); world.cars.push(car);
    }
  }
  ctl.ego = ego; ctl.net = net;
  let nav = null;
  if (W.kind === 'city') { nav = new Navigator(); nav.reset(); nav.newTrip(world, ego, spec.nav.turn ? { turn: spec.nav.turn } : { noTurn: true }); }
  world.scn = { kind: 'scenario', id: spec.id, type: spec.type };
  return { world, nav, ctl };
}

// 매 물리 스텝: 주변 차량 스크립트(가속 프로파일·5차 다항식 차선 변경) · 보행자 돌발 트리거
function scriptStep(world, dt, ctl) {
  ctl.t += dt;
  const net = world.network;
  for (const a of ctl.actors) {
    const A = a.spec, car = a.car;
    if (!car.alive) continue;
    if (ctl.t >= A.aDelay && A.a0 !== 0) {
      const p = accelToPedals(car.v > 0.05 || A.a0 > 0 ? A.a0 : 0, car.v);
      car.controls = { ...car.controls, throttle: p.throttle, brake: car.v <= 0.05 && A.a0 < 0 ? 1 : p.brake };
      car.cruise = A.a0 < 0 ? 0 : car.cruise;
    }
    if (A.lc && ctl.t >= A.lc.delay && !net.isConnector(car.route.path)) {
      const u = (ctl.t - A.lc.delay) / A.lc.duration;
      const o0 = net.laneOffset(a.dir, a.lane0), o1 = net.laneOffset(a.dir, a.laneT);
      car.refOffset = o0 + (o1 - o0) * quintic(u);
      if (!a.lcStarted) { a.lcStarted = true; car.route.lane = a.laneT; car.lcDir = Math.sign(a.laneT - a.lane0) * a.dir; }
      if (u >= 1) car.lcDir = 0;
    }
  }
  for (const P of ctl.peds) {
    if (P.done) continue;
    const ego = ctl.ego;
    if (net.isConnector(ego.route.path)) continue;
    const path = net.paths[ego.route.path];
    for (const cw of path.crosswalks) {
      const a = path.ds(ego.s, cw.s, ego.route.dir);
      if (a > 0 && a < P.trigger) {
        const side = world.rng.chance(0.5) ? 1 : -1;
        world._spawnDart(path, path.wrapS(cw.s), side * (net.edge + 0.6), -side, 'scenario');
        const ped = world.peds[world.peds.length - 1]; ped.speed = P.speed;
        P.done = true; break;
      }
    }
  }
}
