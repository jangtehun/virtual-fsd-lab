// ============================================================================
//  전문가 운전자 (Teacher Policy)
//  - 시뮬레이터 내부 상태(정확한 도로 중심선, 다른 차량/보행자 위치, 신호 상태)를
//    사용할 수 있는 "특권 정책"이다.
//  - 역할: (1) 시범 주행 시 차량 직접 운전  (2) DAgger/사고 피드백 시 "정답 레이블"만 계산
//  - 실험용 AI는 이 모듈을 절대 호출하지 않는다 (AI 입력은 sensors/ 에서만 생성).
// ============================================================================
import { CONFIG } from '../config.js';
import { clamp } from '../util/math.js';
import { routePath, onConnector, pendingTurn, routePoint, routeCurvature } from './route.js';

const V = CONFIG.vehicle;
const IDM = { amax: 2.0, b: 2.5, delta: 4 };
const LAT_ACC = 2.3;   // 커브 허용 횡가속도 (m/s²)
const COMFORT_DEC = 2.2;

// 차량 전방 코리도(목표 차선 진행 구간, 회전 예정이면 회전 경로까지) 안의 장애물 목록
// kind: car(고장 차량 포함) | ped | light(정지선) | box(교차로 건너편 정체 → 정지선 대기) | yield(비보호 좌회전 양보 지점) | cap(비켜 가는 정지 물체: 속도 상한)
// opts.lightDecision(sig, car) → 'stop' | 'go' | null (평가 전용 판단 주입; 없거나 null이면 기존 규칙 그대로 — 기본 경로 불변)
// opts.objectFilter(obj) → false면 그 차량·보행자를 판단에서 뺀다 · opts.pedPredictSec(기본 2.0) — 둘 다 정보 비대칭 반사실 측정 전용(기본값이면 기존과 같음)
export function scanObstacles(world, car, range = 70, opts = null) {
  const net = world.network;
  const P = routePath(world, car);
  const pt = pendingTurn(world, car);
  const dir = P.isConnector ? 1 : car.route.dir;
  const ref = P.isConnector ? 0 : car.refOffset;
  // 탐색 구간: [현재 경로] (+ [회전 경로] — 회전 시작점 이후)
  const segs = [{ P, s0: car.s, dir, lo: Math.min(car.d, ref), hi: Math.max(car.d, ref), aMin: -2,
    aMax: pt && pt.toStart > -2 ? Math.min(range, pt.toStart + 1) : range, base: 0, hint: car.idx }];
  if (pt && pt.toStart > -2 && pt.toStart < range) {
    segs.push({ P: pt.conn, s0: 0, dir: 1, lo: Math.min(0, car.d - ref), hi: Math.max(0, car.d - ref), aMin: 1, aMax: range - pt.toStart, base: pt.toStart, hint: -1 });
  }
  const out = [];
  const range2 = (range + 5) * (range + 5);

  const keep = opts && opts.objectFilter ? opts.objectFilter : null, predT = opts && opts.pedPredictSec !== undefined ? opts.pedPredictSec : 2.0;
  for (const o of world.cars) {
    if (o === car || !o.alive) continue;
    if (keep && !keep(o)) continue;
    const dx = o.x - car.x, dz = o.z - car.z;
    if (dx * dx + dz * dz > range2) continue;
    for (const g of segs) {
      const pr = g.P.project(o.x, o.z, g.hint, Math.ceil(range / g.P.spacing) + 5, false);
      const a = g.P.ds(g.s0, pr.s, g.dir);
      if (a < g.aMin || a > g.aMax) continue;
      const pp = g.P.pointAt(pr.s);
      const th = g.dir > 0 ? pp.heading : pp.heading + Math.PI;
      const rel = o.h - th;
      const ext = Math.abs(Math.cos(rel)) * o.hl + Math.abs(Math.sin(rel)) * o.hw; // 진행방향 투영 반길이
      const latExt = Math.abs(Math.sin(rel)) * o.hl + Math.abs(Math.cos(rel)) * o.hw;
      if (pr.d + latExt < g.lo - car.hw - 0.35 || pr.d - latExt > g.hi + car.hw + 0.35) continue;
      const gap = g.base + a - car.hl - ext;
      // 정지 물체(고장 차량 등)를 차선 변경으로 비켜 가는 중이고 목표 차로와 겹치지 않으면:
      // 정지 대상이 아니라 '속도 상한'으로 처리 — 남은 횡이동을 마칠 시간 안에 도달하지 않을 속도로 접근
      if (o.v < 0.3 && g === segs[0] && !P.isConnector && gap > 1.0) {   // 같은 도로 좌표계(현재 루프 경로)에서만 비교
        const tgt = net.laneOffset(car.route.dir, car.route.lane);
        const overlapTarget = !(pr.d + latExt < tgt - car.hw - 0.35 || pr.d - latExt > tgt + car.hw + 0.35);
        if (!overlapTarget) {
          const needLat = car.hw + latExt + 0.3 - Math.abs(car.d - pr.d);   // 더 벌려야 하는 횡거리
          if (needLat > 0) out.push({ kind: 'cap', vcap: Math.max(0.8, (gap - 1.0) / (needLat / 0.9 + 0.8)), gap, ref: o });
          break;
        }
      }
      // 정지(고장) 차량 뒤에서는 차로를 바꿔 빠져나갈 공간을 충분히 두고 멈춘다
      out.push({ kind: 'car', gap, v: o.v * Math.cos(rel), s0: o.broken ? 12 : car.minGap, ref: o });
      break;
    }
  }

  for (const p of world.peds) {
    if (keep && !keep(p)) continue;
    const dx = p.x - car.x, dz = p.z - car.z;
    if (dx * dx + dz * dz > 50 * 50) continue;
    if (p.state !== 'cross' && Math.abs(p.d) > net.edge + 0.3) continue;
    for (const g of segs) {
      const pr = g.P.project(p.x, p.z, g.hint, 60, false);
      const a = g.P.ds(g.s0, pr.s, g.dir);
      if (a < Math.max(-1, g.aMin) || a > Math.min(50, g.aMax)) continue;
      // 2초 후 예측 위치까지의 횡방향 구간이 코리도와 겹치면 장애물
      const pp = g.P.pointAt(pr.s);
      const vn = -p.vx * pp.tz + p.vz * pp.tx;
      const d1 = pr.d, d2 = pr.d + vn * predT;
      const pmin = Math.min(d1, d2) - 0.6, pmax = Math.max(d1, d2) + 0.6;
      if (pmax < g.lo - car.hw - 0.3 || pmin > g.hi + car.hw + 0.3) continue;
      out.push({ kind: 'ped', gap: g.base + a - car.hl - 0.6, v: 0, s0: 2.5, ref: p });
      break;
    }
  }

  // 신호등 정지선
  const sig = nextSignal(world, car);
  if (sig && sig.stopDist > -0.5 && sig.stopDist < range) {
    const stopDistComfort = (car.v * car.v) / (2 * 3.5);
    const dec = opts && opts.lightDecision ? opts.lightDecision(sig, car) : null;
    if (dec === 'stop' || (dec !== 'go' && (sig.state === 'red' || (sig.state === 'yellow' && sig.stopDist > stopDistComfort)))) {
      out.push({ kind: 'light', gap: sig.stopDist, v: 0, s0: 1.5, ref: sig });
    }
  }
  // 꼬리 물기 방지: 교차로 건너편에 자리가 없으면(정체 차량) 정지선에서 기다린다 (회전 예정이면 회전 경로 쪽 기준)
  if (sig && sig.stopDist > -0.5 && sig.stopDist < 40) {
    const exitEnd = sig.stopDist + 2 * (net.boxHalf + 4.2) + car.hl * 2 + 3;
    for (const o of out) {
      if (o.kind === 'car' && o.gap > sig.stopDist + 1 && o.gap < exitEnd && o.v < 1.5) {
        out.push({ kind: 'box', gap: sig.stopDist, v: 0, s0: 1.5, ref: sig });
        break;
      }
    }
  }
  // 비보호 좌회전: 교차로 진입 지점(앞범퍼가 교차 도로에 들어가기 직전)에서 맞은편 직진 차량에 양보
  if (pt && car.plan.turn === 'left') {
    const path = net.paths[car.route.path];
    const inter = net.intersections[car.plan.inter];
    const sY = path.wrapS(inter.s[path.id] - car.route.dir * (net.halfRoad + 0.6));
    const gapY = path.ds(car.s, sY, car.route.dir) - car.hl;
    if (gapY > -0.8 && gapY < range && oncomingConflict(world, car, inter)) {
      out.push({ kind: 'yield', gap: Math.max(0.05, gapY), v: 0, s0: 0.5, ref: inter });
    }
  }
  return out;
}

// 맞은편 직진 차량이 비보호 좌회전 경로와 충돌할 수 있는지 (도착 예상 시간 기준 간격 수용 판단)
export function oncomingConflict(world, car, inter) {
  const net = world.network;
  const path = net.paths[car.route.path];
  const interS = inter.s[path.id];
  const odir = -car.route.dir;
  for (const o of world.cars) {
    if (!o.alive || o === car || o.route.path !== car.route.path || o.route.dir !== odir) continue;
    const a = path.ds(o.s, interS, odir);          // 맞은편 차량 → 교차로 중심까지 (진행 방향 기준)
    if (a < -5.5 || a > 90) continue;               // 이미 지나갔거나 아주 멂
    if (o.plan && o.plan.inter === inter.id && o.plan.turn === 'right' && o.plan.conn >= 0) continue; // 맞은편 우회전은 평행 진출
    if (a < net.boxHalf + 1) return true;           // 교차로 안/진입 중
    const tta = (a - net.boxHalf) / Math.max(o.v, 0.3);
    if (tta < CONFIG.turns.yieldGap) return true;
  }
  return false;
}

// 경로상 다음 신호 교차로 (정지선까지 거리: 차량 앞범퍼 기준)
export function nextSignal(world, car) {
  const net = world.network;
  const path = net.path(car.route.path);   // 회전 경로에는 신호가 없음 (intersections = [])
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

// 커브(회전 경로 포함)를 고려한 목표 속도
// look: 지도 곡률을 미리 보는 거리(m, 기본 60) — opts.curveLookahead로 반사실 측정 시에만 바꾼다
function curveSpeed(world, car, vCruise, look = 60) {
  let v = vCruise;
  for (let x = 0; x <= look; x += 2) {
    const k = Math.abs(routeCurvature(world, car, x)) + 1e-4;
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

// 순수 추종(Pure Pursuit) 조향 — 회전 경로 근처에서는 전방 주시 거리를 줄여 코너 안쪽 절삭을 막는다
export function purePursuitSteer(world, car, offset) {
  const pt = pendingTurn(world, car);
  const turning = onConnector(world, car) || (pt && pt.toStart < 8);
  const Ld = turning ? clamp(2.2 + 0.3 * car.v, 3, 8) : clamp(4 + 0.45 * car.v, 5, 12);
  const tp = routePoint(world, car, Ld, offset);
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
export function expertAction(world, car, opts = null) {
  const steer = purePursuitSteer(world, car, car.refOffset);
  const vCruise = Math.min(car.cruise, V.maxSpeed);
  const v0 = Math.max(0.5, curveSpeed(world, car, vCruise, opts && opts.curveLookahead !== undefined ? opts.curveLookahead : 60));
  const v = car.v;
  let a = IDM.amax * (1 - Math.pow(v / v0, IDM.delta));
  const pt = pendingTurn(world, car);
  const turnNear = onConnector(world, car) || (pt && pt.toStart < 60);
  let reason = v0 < vCruise - 0.5 ? (turnNear ? 'turn' : 'curve') : 'cruise';
  let lead = null;

  const obs = scanObstacles(world, car, 70, opts);
  for (const o of obs) {
    if (o.kind === 'cap') {
      const ai = IDM.amax * (1 - Math.pow(v / Math.max(0.5, o.vcap), IDM.delta));
      if (ai < a) { a = ai; reason = 'hazard'; }
      continue;
    }
    const gap = Math.max(0.05, o.gap);
    const dv = v - o.v;
    const T = o.kind === 'car' ? car.headway : 0.6;
    const sStar = o.s0 + Math.max(0, v * T + (v * dv) / (2 * Math.sqrt(IDM.amax * IDM.b)));
    const ai = IDM.amax * (1 - Math.pow(v / v0, IDM.delta) - (sStar / gap) ** 2);
    if (ai < a) {
      a = ai;
      reason = o.kind === 'car' || o.kind === 'box' ? (o.ref.broken ? 'hazard' : 'follow') : o.kind === 'ped' ? (o.ref.dart ? 'hazard' : 'pedestrian') : o.kind === 'yield' ? 'yield' : 'red light';
    }
    if (o.kind === 'car' && (!lead || o.gap < lead.gap)) lead = o;
    if (o.gap < 1.0 && o.kind !== 'light' && o.kind !== 'yield' && o.kind !== 'box') { a = -V.maxBrake; reason = (o.ref.broken || o.ref.dart) ? 'hazard' : 'emergency'; }
  }
  a = clamp(a, -V.maxBrake, V.maxAccel);
  const ped = accelToPedals(a, v);
  return { steer, throttle: ped.throttle, brake: ped.brake, targetSpeed: v0, reason, lead, obstacles: obs };
}

// ----------------------------------------------------------------------------
// 보조 인지 정답 레이블 (멀티태스크 학습용) — 특권 정보로 계산, 학습 정답(y)에만 사용
//  [laneOffset, curvature, ttc, light(none, red, yellow, green)]  (총 7)
//  laneOffset: 차선 중심(플래너 기준선) 대비 우측 + 횡오차 / (차선폭/2), [-1.5,1.5] → tanh 범위에 맞춰 1.5로 나눠 저장
// ----------------------------------------------------------------------------
export const PERC_N = 7;
export const LIGHT_CLASSES = ['none', 'red', 'yellow', 'green'];
export function extractPerceptionLabels(world, car, obstacles) {
  const P = routePath(world, car);
  const dir = P.isConnector ? 1 : car.route.dir;
  const ref = P.isConnector ? 0 : car.refOffset;
  const lane = clamp((dir * (car.d - ref)) / (CONFIG.road.laneWidth * 0.5), -1.5, 1.5) / 1.5;
  let k = 0;
  for (const x of [5, 10, 15, 20]) k += routeCurvature(world, car, x);
  const curv = clamp((k / 4) * 20, -1, 1);
  // TTC: 코리도 안 장애물(차량/보행자)과의 최단 충돌 여유시간 → 근접도 (4초 이상 0, 1초 이내 1)
  let ttc = Infinity;
  for (const o of obstacles || scanObstacles(world, car)) {
    if (o.kind !== 'car' && o.kind !== 'ped') continue;
    if (o.gap <= 0.05) { ttc = 0; break; }
    const closing = car.v - o.v;
    if (closing > 0.1) ttc = Math.min(ttc, o.gap / closing);
  }
  const ttcProx = clamp((4 - ttc) / 3, 0, 1);
  const light = [1, 0, 0, 0];
  const sig = nextSignal(world, car);
  if (sig && sig.stopDist > -0.5 && sig.stopDist < 50) {
    light[0] = 0; light[sig.state === 'red' ? 1 : sig.state === 'yellow' ? 2 : 3] = 1;
  }
  return [lane, curv, ttcProx, ...light];
}

// 목표 차선의 간격이 안전한지 (특권 정보: NPC/전문가 플래너용)
export function laneGapSafe(world, car, newLane) {
  if (onConnector(world, car)) return false;
  const net = world.network;
  const path = net.paths[car.route.path];
  const newOff = net.laneOffset(car.route.dir, newLane);
  for (const o of world.cars) {
    if (o === car || !o.alive) continue;
    const dx = o.x - car.x, dz = o.z - car.z;
    if (dx * dx + dz * dz > 40 * 40) continue;
    const pr = path.project(o.x, o.z, car.idx, 45, false);
    const a = path.ds(car.s, pr.s, car.route.dir);
    if (Math.abs(pr.d - newOff) < 2.6 && a > -15 && a < 22) return false;
  }
  return true;
}

// 차선 변경 요청: 방향지시등을 blinkerLead초 켠 뒤 실제 차선 변경 (world.step에서 실행)
export function requestLaneChange(car, newLane) {
  if (car.lcPending || car.lcDir !== 0 || newLane === car.route.lane) return false;
  car.lcPending = { lane: newLane, dir: newLane > car.route.lane ? 1 : -1, t: CONFIG.turns.blinkerLead };
  return true;
}

// 무작위 차선 변경 플래너 (NPC 및 전문가 시범 주행용). 회전 예정/교차로 부근에서는 하지 않음.
export function planLaneChange(world, car, prob) {
  if (car.lcDir !== 0 || car.lcPending || car.v < 4 || car.broken) return;
  if (onConnector(world, car) || (car.plan && car.plan.conn >= 0)) return;
  if (!world.rng.chance(prob)) return;
  const net = world.network;
  const sig = nextSignal(world, car);
  if (sig && sig.toCenter < 45 && sig.toCenter > -net.boxHalf) return;
  const nLanes = CONFIG.road.lanesPerDirection;
  const cand = [];
  if (car.route.lane > 0) cand.push(car.route.lane - 1);
  if (car.route.lane < nLanes - 1) cand.push(car.route.lane + 1);
  const newLane = world.rng.pick(cand);
  if (!laneGapSafe(world, car, newLane)) return;
  requestLaneChange(car, newLane);
}
