// ============================================================================
//  전문가 운전자 (Teacher Policy)
//  - 시뮬레이터 내부 상태(정확한 도로 중심선, 다른 차량/보행자 위치, 신호 상태)를
//    사용할 수 있는 "특권 정책"이다.
//  - 역할: (1) 시범 주행 시 차량 직접 운전  (2) DAgger/사고 피드백 시 "정답 레이블"만 계산
//  - 실험용 AI는 이 모듈을 절대 호출하지 않는다 (AI 입력은 sensors/ 에서만 생성).
// ============================================================================
import { CONFIG } from '../config.js';
import { clamp } from '../util/math.js';

const V = CONFIG.vehicle;
const IDM = { amax: 2.0, b: 2.5, delta: 4 };
const LAT_ACC = 2.3;   // 커브 허용 횡가속도 (m/s²)
const COMFORT_DEC = 2.2;

// 경로 진행 방향 heading
function travelHeading(path, s, dir) {
  const p = path.pointAt(s);
  return dir > 0 ? p.heading : p.heading + Math.PI;
}

// 차량 전방 코리도(목표 차선 진행 구간) 안의 장애물 목록
export function scanObstacles(world, car, range = 70) {
  const net = world.network;
  const path = net.paths[car.route.path];
  const dir = car.route.dir;
  const lo = Math.min(car.d, car.refOffset), hi = Math.max(car.d, car.refOffset);
  const out = [];
  const range2 = (range + 5) * (range + 5);

  for (const o of world.cars) {
    if (o === car || !o.alive) continue;
    const dx = o.x - car.x, dz = o.z - car.z;
    if (dx * dx + dz * dz > range2) continue;
    const pr = path.project(o.x, o.z, car.idx, Math.ceil(range / path.spacing) + 5, false);
    const a = path.ds(car.s, pr.s, dir);
    if (a < -2 || a > range) continue;
    const th = travelHeading(path, pr.s, dir);
    const rel = o.h - th;
    const ext = Math.abs(Math.cos(rel)) * o.hl + Math.abs(Math.sin(rel)) * o.hw; // 진행방향 투영 반길이
    const latExt = Math.abs(Math.sin(rel)) * o.hl + Math.abs(Math.cos(rel)) * o.hw;
    if (pr.d + latExt < lo - car.hw - 0.35 || pr.d - latExt > hi + car.hw + 0.35) continue;
    const gap = a - car.hl - ext;
    out.push({ kind: 'car', gap, v: o.v * Math.cos(rel), s0: car.minGap, ref: o });
  }

  for (const p of world.peds) {
    const dx = p.x - car.x, dz = p.z - car.z;
    if (dx * dx + dz * dz > 50 * 50) continue;
    if (p.state !== 'cross' && Math.abs(p.d) > net.edge + 0.3) continue;
    const pr = path.project(p.x, p.z, car.idx, 60, false);
    const a = path.ds(car.s, pr.s, dir);
    if (a < -1 || a > 50) continue;
    // 1.5초 후 예측 위치까지의 횡방향 구간이 코리도와 겹치면 장애물
    const pt = path.pointAt(pr.s);
    const vn = -p.vx * pt.tz + p.vz * pt.tx;
    const d1 = pr.d, d2 = pr.d + vn * 2.0;
    const pmin = Math.min(d1, d2) - 0.6, pmax = Math.max(d1, d2) + 0.6;
    if (pmax < lo - car.hw - 0.3 || pmin > hi + car.hw + 0.3) continue;
    out.push({ kind: 'ped', gap: a - car.hl - 0.6, v: 0, s0: 2.5, ref: p });
  }

  // 신호등 정지선
  const sig = nextSignal(world, car);
  if (sig && sig.stopDist > -0.5 && sig.stopDist < range) {
    const stopDistComfort = (car.v * car.v) / (2 * 3.5);
    if (sig.state === 'red' || (sig.state === 'yellow' && sig.stopDist > stopDistComfort)) {
      out.push({ kind: 'light', gap: sig.stopDist, v: 0, s0: 1.5, ref: sig });
    }
  }
  return out;
}

// 경로상 다음 신호 교차로 (정지선까지 거리: 차량 앞범퍼 기준)
export function nextSignal(world, car) {
  const net = world.network;
  const path = net.paths[car.route.path];
  const dir = car.route.dir;
  let best = null;
  for (const { s, inter } of path.intersections) {
    const toCenter = path.ds(car.s, s, dir);
    if (toCenter < -net.boxHalf || toCenter > 120) continue;
    const stopS = net.stopLineS(path, s, dir);
    const stopDist = path.ds(car.s, stopS, dir) - car.hl;
    if (!best || toCenter < best.toCenter) {
      best = { inter, toCenter, stopDist, stopS, state: world.lights.state(inter.id, path.id) };
    }
  }
  return best;
}

// 커브를 고려한 목표 속도
function curveSpeed(path, car, vCruise) {
  let v = vCruise;
  for (let x = 0; x <= 60; x += 3) {
    const k = Math.abs(path.curvatureAt(car.s + car.route.dir * x)) + 1e-4;
    const vc = Math.sqrt(LAT_ACC / k);
    v = Math.min(v, Math.sqrt(vc * vc + 2 * COMFORT_DEC * x));
  }
  return v;
}

// 원하는 가속도 → (throttle, brake) 변환 (차량 저항 보상 포함)
export function accelToPedals(a, v) {
  const resist = V.drag * v + (v > 0.05 ? 0.15 : 0);
  const need = a + resist;
  if (need >= 0) return { throttle: clamp(need / V.maxAccel, 0, 1), brake: 0 };
  return { throttle: 0, brake: clamp(-need / V.maxBrake, 0, 1) };
}

// 순수 추종(Pure Pursuit) 조향
export function purePursuitSteer(world, car, offset) {
  const path = world.network.paths[car.route.path];
  const Ld = clamp(4 + 0.45 * car.v, 5, 12);
  const tp = path.pointAt(car.s + car.route.dir * Ld, offset);
  const dx = tp.x - car.x, dz = tp.z - car.z;
  const c = Math.cos(car.h), s = Math.sin(car.h);
  const lx = dx * c + dz * s;      // 전방
  const ly = -dx * s + dz * c;     // 우측
  if (lx < 0.5) return Math.sign(ly || 1);
  const kappa = (2 * ly) / (lx * lx + ly * ly);
  const delta = Math.atan(V.wheelBase * kappa);
  return clamp(delta / V.maxSteerAngle, -1, 1);
}

// ----------------------------------------------------------------------------
// 전문가 행동 (정답 레이블). 차량 상태와 월드 상태만으로 결정되는 순수 함수.
// ----------------------------------------------------------------------------
export function expertAction(world, car) {
  const path = world.network.paths[car.route.path];
  const steer = purePursuitSteer(world, car, car.refOffset);

  const vCruise = Math.min(car.cruise, V.maxSpeed);
  const v0 = Math.max(0.5, curveSpeed(path, car, vCruise));
  const v = car.v;
  let a = IDM.amax * (1 - Math.pow(v / v0, IDM.delta));
  let reason = v0 < vCruise - 0.5 ? 'curve' : 'cruise';
  let lead = null;

  const obs = scanObstacles(world, car);
  for (const o of obs) {
    const gap = Math.max(0.05, o.gap);
    const dv = v - o.v;
    const T = o.kind === 'car' ? car.headway : 0.6;
    const sStar = o.s0 + Math.max(0, v * T + (v * dv) / (2 * Math.sqrt(IDM.amax * IDM.b)));
    const ai = IDM.amax * (1 - Math.pow(v / v0, IDM.delta) - (sStar / gap) ** 2);
    if (ai < a) { a = ai; reason = o.kind === 'car' ? 'follow' : o.kind === 'ped' ? 'pedestrian' : 'red light'; }
    if (o.kind === 'car' && (!lead || o.gap < lead.gap)) lead = o;
    if (o.gap < 1.0 && o.kind !== 'light') { a = -V.maxBrake; reason = 'emergency'; }
  }
  a = clamp(a, -V.maxBrake, V.maxAccel);
  // 정지 상태에서 장애물 앞이면 제동 유지
  const ped = accelToPedals(a, v);
  return { steer, throttle: ped.throttle, brake: ped.brake, targetSpeed: v0, reason, lead };
}

// 차선 변경 플래너 (NPC 및 전문가 시범 주행용). 안전 확인 후 목표 차선만 바꾼다.
export function planLaneChange(world, car, prob) {
  if (car.lcDir !== 0 || car.v < 4) return;
  if (!world.rng.chance(prob)) return;
  const net = world.network;
  const path = net.paths[car.route.path];
  const sig = nextSignal(world, car);
  if (sig && sig.toCenter < 45 && sig.toCenter > -net.boxHalf) return;
  const nLanes = CONFIG.road.lanesPerDirection;
  const cand = [];
  if (car.route.lane > 0) cand.push(car.route.lane - 1);
  if (car.route.lane < nLanes - 1) cand.push(car.route.lane + 1);
  const newLane = world.rng.pick(cand);
  const newOff = net.laneOffset(car.route.dir, newLane);
  // 목표 차선 간격 확인
  for (const o of world.cars) {
    if (o === car || !o.alive) continue;
    const dx = o.x - car.x, dz = o.z - car.z;
    if (dx * dx + dz * dz > 40 * 40) continue;
    const pr = path.project(o.x, o.z, car.idx, 45, false);
    const a = path.ds(car.s, pr.s, car.route.dir);
    if (Math.abs(pr.d - newOff) < 2.6 && a > -15 && a < 22) return;
  }
  car.lcDir = newLane > car.route.lane ? 1 : -1;
  car.route.lane = newLane;
}
