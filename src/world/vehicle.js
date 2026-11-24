// 차량 상태와 키네마틱 자전거 모델(Bicycle Model)
// 조향 steer ∈ [-1,1] (+ = 우회전), throttle ∈ [0,1], brake ∈ [0,1]
import { CONFIG } from '../config.js';
import { clamp, wrapAngle } from '../util/math.js';

const V = CONFIG.vehicle;
let nextId = 1;

export function createVehicle(kind, opts = {}) {
  return {
    id: nextId++,
    kind,                       // 'ego' | 'npc'
    x: 0, z: 0, h: 0,           // 위치, 진행방향(heading)
    v: 0,                       // 속도 (m/s)
    steerAngle: 0,              // 실제 앞바퀴 조향각 (rad)
    accel: 0, yawRate: 0, latAccel: 0,
    hl: V.length / 2, hw: V.width / 2,
    route: { path: 0, dir: 1, lane: 0 }, // 경로/방향/목표 차선
    refOffset: 0,               // 차선 변경 시 부드럽게 이동하는 기준 오프셋 (플래너 상태)
    lcDir: 0,                   // 진행 중인 차선 변경 방향 (-1 좌, +1 우, 0 없음)
    lcPending: null,            // 방향지시등 점등 후 대기 중인 차선 변경 { lane, dir, t }
    plan: null,                 // 예정된 교차로 회전 { conn(회전 경로 id), turn: 'left'|'right', inter }
    planInter: -1,              // 회전 여부를 이미 결정한 교차로 (NPC)
    blinker: 0,                 // 방향지시등: -1 좌, 0 꺼짐, 1 우, 2 비상등
    broken: false,              // 고장 정차 차량 (돌발 시나리오)
    s: 0, d: 0, idx: -1,        // 경로 투영 결과 캐시
    style: opts.style || 'normal',
    cruise: opts.cruise || 11,
    headway: opts.headway || 1.5,
    minGap: opts.minGap || 3,
    controls: { steer: 0, throttle: 0, brake: 0 },
    driver: opts.driver || 'expert',
    alive: true, respawnTimer: 0,
    stopTimer: 0,
    color: opts.color || 0x8a8f98,
  };
}

export function stepVehicle(car, dt) {
  const c = car.controls;
  const steer = clamp(c.steer, -1, 1), thr = clamp(c.throttle, 0, 1), brk = clamp(c.brake, 0, 1);
  const target = steer * V.maxSteerAngle;
  const maxD = V.steerRate * dt;
  car.steerAngle += clamp(target - car.steerAngle, -maxD, maxD);

  const v0 = car.v;
  let a = thr * V.maxAccel - V.drag * v0 - (v0 > 0.05 ? 0.15 : 0);
  if (v0 > 0) a -= brk * V.maxBrake;
  let v = v0 + a * dt;
  if (v < 0) v = 0;
  if (v > V.maxSpeed * 1.15) v = V.maxSpeed * 1.15;
  car.v = v;
  car.accel = (v - v0) / dt;
  const vm = (v0 + v) / 2;
  car.yawRate = (vm / V.wheelBase) * Math.tan(car.steerAngle);
  car.h = wrapAngle(car.h + car.yawRate * dt);
  car.x += vm * Math.cos(car.h) * dt;
  car.z += vm * Math.sin(car.h) * dt;
  car.latAccel = vm * car.yawRate;
}

// 현재 조향/가감속을 유지했을 때의 미래 궤적 (시각화용: 파란 예상 경로)
export function rolloutPath(car, controls, seconds = 3, dt = 0.1) {
  const c = { ...car, controls: { ...controls } };
  const pts = [];
  for (let t = 0; t < seconds; t += dt) {
    stepVehicle(c, dt);
    pts.push([c.x, c.z]);
  }
  return pts;
}

export function carBox(car, margin = 0) {
  return { x: car.x, z: car.z, h: car.h, hl: car.hl + margin, hw: car.hw + margin };
}
