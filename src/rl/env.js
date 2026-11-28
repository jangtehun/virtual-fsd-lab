// ============================================================================
//  V3 헤드리스 주행 환경: reset(seed, level) → obs / step(action) → { obs, reward, done, truncated, info }
//  Three.js·DOM 의존 없음 → Node(학습) · Web Worker · 브라우저 관전 공용
//  - 관측: ObservationBuilder (물리 센서 45 × 3프레임)
//  - 행동: [조향, 종방향 a] ∈ [-1,1], a × 7m/s² → accelToPedals (가속·제동 동시 입력 없음)
//  - 보상: 경로 진행 거리(12m/s 상한) / 10m. 즉시 종료 −10: 충돌·도로 이탈·역주행·적색 침범·차선 이탈·정체
//  - 교관(학습 전용, instructor.k > 0): 위기 직전 에이전트 구간을 끊고(−2) 1초간 전문가가 운전, 그 샘플은 bcBuffer로만
//  채점·교관은 시뮬레이터 정답값을 쓰지만 관측에는 절대 들어가지 않는다.
// ============================================================================
import { CONFIG } from '../config.js';
import { World } from '../world/world.js';
import { SensorSuite } from '../sensors/sensorSuite.js';
import { Navigator } from '../agents/navigator.js';
import { expertAction, accelToPedals, nextSignal, scanObstacles } from '../agents/expert.js';
import { RNG, wrapAngle, clamp } from '../util/math.js';
import { getTrack, placeCar, makeStageWorld, laneErrorNearest, laneIndexNearest, cityVariant } from '../ai/scenarios.js';
import { ObservationBuilder, OBS_N } from './obs.js';
import { buildScenarioWorld } from '../scenarios/generator.js';

export const ACT_N = 2, ACCEL_SCALE = 7, PRIV_N = 9;
export const V_CAP = 12, FAIL_PEN = 10;   // 보상: 진행 거리는 12m/s까지만 인정 (과속으로 점수 벌기 방지) · 실패 −10
const DEG = Math.PI / 180;

// 레벨 정의: L1 완만한 코스 · L2 + NPC 추종·추월 · L3 도시 신호·회전 · L4 돌발 이벤트
export const LEVELS = {
  1: { name: 'L1 · 완만한 코스 차선 유지', world: 'track', minR: 60, lanes: 2, npc: 0, seconds: 60, departSec: 0.3 },
  2: { name: 'L2 · 앞차 추종·추월', world: 'track', minR: 60, lanes: 2, npc: 8, seconds: 60, departSec: 1.5 },
  3: { name: 'L3 · 도시 신호·회전', world: 'city', stage: 3, seconds: 60, departSec: 1.5, turnStrict: true },
  4: { name: 'L4 · 끼어들기·딜레마 존·고장 차량', world: 'city', stage: 5, seconds: 60, departSec: 1.5, turnStrict: true },
  // 평가 전용: L3와 같은 과제를 시드마다 다른 '변형 도시'에서 (학습에는 쓰지 않음 → 미학습 도로 일반화 검증)
  5: { name: 'L3U · 미학습 변형 도시 신호·회전', world: 'city', stage: 3, variant: true, seconds: 60, departSec: 1.5, turnStrict: true },
};

// 연속 행동 → 차량 제어
export function actionToControls(a, v) {
  const steer = clamp(a[0], -1, 1), acc = clamp(a[1], -1, 1) * ACCEL_SCALE;
  const p = accelToPedals(acc, v);
  return { steer, throttle: p.throttle, brake: p.brake, accelNorm: clamp(a[1], -1, 1) };
}
// 전문가 페달 → 정규화 종방향 명령 (accelToPedals의 역변환, BC 레이블용)
export function pedalsToAccelNorm(thr, brk, v) {
  const V = CONFIG.vehicle, resist = V.drag * v + (v > 0.05 ? 0.15 : 0);
  const need = thr > 0 ? thr * V.maxAccel : -brk * V.maxBrake;
  return clamp((need - resist) / ACCEL_SCALE, -1, 1);
}

export class DrivingEnv {
  constructor(opts = {}) {
    this.opts = opts;
    this.instructor = { k: opts.instructorK ?? 0 };   // κ: 0이면 교관 끔
    this.bcBuffer = null;                                // 교관 개입 샘플 { obs, act } 목록 (학습 루프가 비움)
    this.dt = CONFIG.sim.dt;
    this.sub = Math.max(1, Math.round(CONFIG.sim.physicsHz / CONFIG.sensors.sensorHz));
  }

  reset(seed, level = 1) {
    const L = (this.L = LEVELS[level]);
    this.level = level; this.seed = seed;
    this.rng = new RNG((seed * 2654435761) >>> 0 || 1);
    let world;
    if (L.world === 'track') {
      const net = getTrack(seed, L.lanes, L.minR);
      world = new World(seed, { network: net, npcCount: L.npc, pedCount: 0, hazards: false });
      world.npcController = null;
      const r = world.rng, ego = world.ego, path = net.paths[0];
      for (let t = 0; t < 40; t++) {
        const dir = r.chance(0.5) ? 1 : -1, lane = r.int(L.lanes), s0 = r.range(0, path.length);
        const p = path.pointAt(s0, net.laneOffset(dir, lane));
        if (world.cars.some((o) => o !== ego && o.alive && Math.hypot(o.x - p.x, o.z - p.z) < 25) && t < 39) continue;
        placeCar(world, ego, { pathId: 0, dir, lane, s: s0, lat: r.range(-0.3, 0.3), headingErr: r.range(-5, 5) * DEG, speed: r.range(6, 11) });
        break;
      }
      ego.dyn = { grip: r.range(0.75, 1.0), steerGain: r.range(0.9, 1.1), accelGain: r.range(0.85, 1.1) };
      this.nav = null;
    } else {
      world = makeStageWorld(L.stage, seed, L.variant ? { network: cityVariant(seed) } : {}).world;
      this.nav = new Navigator(); this.nav.reset(); this.nav.newTrip(world, world.ego);
    }
    return this._begin(world);
  }

  // 시나리오 생성기(JSON 명세)로 에피소드 시작. spec은 src/scenarios/generator.js 형식
  resetScenario(spec) {
    this.L = { name: spec.id, world: spec.world.kind, seconds: spec.duration, departSec: spec.world.kind === 'track' && spec.world.lanes === 2 ? 0.3 : 1.5, turnStrict: spec.world.kind === 'city' };
    this.level = 'scenario'; this.seed = spec.seed; this.spec = spec;
    this.rng = new RNG((spec.seed * 2654435761 + 97) >>> 0 || 1);
    const built = buildScenarioWorld(spec);
    this.nav = built.nav;
    return this._begin(built.world, spec.sensor);
  }

  // 공통 에피소드 시작 (센서·관측·통계). sensor: 시나리오의 센서 조건 덮어쓰기
  _begin(world, sensor = null) {
    this.world = world; this.ego = world.ego;
    this.sensors = new SensorSuite({ rng: this.rng }); this.sensors.reset(); this.sensors.lidarNoise = sensor && sensor.lidarNoise !== undefined ? sensor.lidarNoise : 0.005;
    this.obsB = new ObservationBuilder(this.sensors, this.rng, { reflMode: this.opts.reflMode, trace: this.opts.trace, reflNoise: sensor ? sensor.reflNoise : undefined });
    const gain = this.rng.range(0.85, 1.15), amb = this.rng.range(0.02, 0.1);
    this.obsB.reset({ roadGain: sensor && sensor.roadGain !== undefined ? sensor.roadGain : gain, ambient: sensor && sensor.ambient !== undefined ? sensor.ambient : amb });
    this.prev = { steer: 0, accel: 0 };
    this.t = 0; this.departT = 0; this.wrongT = 0; this.stallT = 0; this.lcActive = false; this._lane = undefined; this._sig = null;
    this.stats = { dist: 0, laneAbs: 0, laneN: 0, interventions: 0, decisions: 0, turns: 0, turnMiss: 0, signals: 0, arrivals: 0 };
    this.obs = this._observe();
    return this.obs;
  }

  _observe() {
    const w = this.world, ego = this.ego, dtS = this.dt * this.sub;
    const rad = this.sensors.radar(w, ego, dtS);
    if (this.nav) {
      const gi = this.sensors.gnssImu(w, ego, this.nav, dtS);
      this.nav.plan(w, ego, { gps: gi.gps, imu: gi.imu, radar: rad, route: gi.route, dt: dtS }, 0);
    }
    return this.obsB.push(this.obsB.frame(w, ego, this.nav, this.prev, dtS, rad));
  }

  // 전문가 행동 (정규화 [조향, a]) — BC 레이블·교관 전용 (특권 정보)
  expertAct() {
    const a = expertAction(this.world, this.ego);
    return [a.steer, pedalsToAccelNorm(a.throttle, a.brake, this.ego.v)];
  }

  /**
   * 특권 상태 (비대칭 Critic 전용, PRIV_N = 9). 학습 중 가치 추정에만 쓰이며 Actor 관측·내보낸 정책에는 절대 들어가지 않는다.
   *  [0] 부호 있는 차선 오차/1.75  [1] 진행 방향 오차/45°  [2..4] 다음 신호 적·황·녹 원-핫  [5] 정지선 거리/100
   *  [6] 앞 장애물 TTC/10  [7] 앞 장애물 간격/60  [8] 지시 차선 ≠ 현재 차선
   */
  privileged(out = new Float32Array(PRIV_N)) {
    const w = this.world, ego = this.ego, net = w.network;
    out.fill(0);
    if (!net.isConnector(ego.route.path)) {
      out[0] = clamp(laneErrorNearest(w, ego) / 1.75, -1.5, 1.5);
      const p = net.path(ego.route.path).pointAt(ego.s), tg = ego.route.dir < 0 ? p.heading + Math.PI : p.heading;
      out[1] = clamp(wrapAngle(ego.h - tg) / (45 * DEG), -2, 2);
      out[8] = ego.route.lane !== laneIndexNearest(w, ego) ? 1 : 0;
      const ns = this.nav ? nextSignal(w, ego) : null;
      if (ns) { out[2 + ['red', 'yellow', 'green'].indexOf(ns.state)] = 1; out[5] = clamp(ns.stopDist / 100, -0.1, 1); } else out[5] = 1;
    } else out[5] = 1;
    let ttc = 10, gap = 60;
    for (const o of scanObstacles(w, ego, 60)) {
      if (o.kind === 'cap' || o.kind === 'yield' || o.kind === 'light') continue;
      gap = Math.min(gap, o.gap); const cl = ego.v - (o.v || 0); if (cl > 0.1) ttc = Math.min(ttc, o.gap / cl);
    }
    out[6] = Math.max(0, ttc) / 10; out[7] = Math.max(0, gap) / 60;
    return out;
  }

  // 교관 개입 조건 (κ가 작을수록 늦게 개입, 0이면 끔)
  _needsInstructor() {
    const k = this.instructor.k;
    if (!(k > 0)) return false;
    const w = this.world, ego = this.ego, net = w.network;
    if (!net.isConnector(ego.route.path)) {
      if (Math.abs(laneErrorNearest(w, ego)) > 0.75 - 0.2 * k) return true;
      const p = net.path(ego.route.path).pointAt(ego.s), tg = ego.route.dir < 0 ? p.heading + Math.PI : p.heading;
      if (Math.abs(wrapAngle(ego.h - tg)) > (35 - 10 * k) * DEG) return true;
    }
    for (const o of scanObstacles(w, ego, 60)) {
      if (o.kind === 'cap' || o.kind === 'yield') continue;
      const closing = ego.v - (o.v || 0);
      if (closing > 0.5 && o.gap / closing < 1.5 * k) return true;
      if (o.kind === 'light' && ego.v > 1 && o.gap < (ego.v * ego.v) / (2 * 5) + 2 * k) return true;
    }
    return false;
  }

  step(action) {
    const L = this.L, w = this.world, ego = this.ego, net = w.network;
    let reward = 0, done = false, truncated = false, reason = null, intervened = false;
    if (this._needsInstructor()) {
      // 에이전트 구간 종료 → 1초 동안 전문가 운전 (샘플은 BC 버퍼로만)
      intervened = true; this.stats.interventions++;
      for (let k = 0; k < Math.round(1.0 / (this.dt * this.sub)) && !reason; k++) {
        const ea = this.expertAct();
        if (this.bcBuffer) this.bcBuffer.push({ obs: this.obs.slice(), act: ea });
        reason = this._advance(ea).reason;
        this.prev = { steer: ea[0], accel: ea[1] };
        this.obs = this._observe();
      }
      reward = -2; done = true;
      if (reason) { reward -= FAIL_PEN; }
      return { obs: this.obs, reward, done, truncated: false, info: { intervened, reason, reset: !!reason } };
    }
    const r = this._advance(action);
    reward += r.progress / 10;
    if (r.reason) { reward -= FAIL_PEN; done = true; reason = r.reason; }
    else if (this.t >= L.seconds) truncated = true;
    this.prev = { steer: clamp(action[0], -1, 1), accel: clamp(action[1], -1, 1) };
    this.obs = this._observe();
    return { obs: this.obs, reward, done, truncated, info: { intervened, reason, reset: done || truncated } };
  }

  // 결정 1회 (물리 sub 스텝): 진행 거리와 종료 사유
  _advance(action) {
    const L = this.L, w = this.world, ego = this.ego, net = w.network, dt = this.dt;
    const c = actionToControls(action, ego.v);
    let progress = 0, reason = null;
    for (let k = 0; k < this.sub && !reason; k++) {
      ego.controls = { steer: c.steer, throttle: c.throttle, brake: c.brake }; ego.driver = 'ppo';
      w.step(dt); this.t += dt;
      // 코스에서는 차선을 바꾸면 그 차선이 현재 차선 (교관·채점 기준선 동기화)
      if (!this.nav && !net.isConnector(ego.route.path)) { const ln = laneIndexNearest(w, ego); if (ln !== ego.route.lane) { ego.route.lane = ln; ego.refOffset = net.laneOffset(ego.route.dir, ln); } }
      const path = net.path(ego.route.path), p = path.pointAt(ego.s), tg = ego.route.dir < 0 ? p.heading + Math.PI : p.heading;
      const err = wrapAngle(ego.h - tg), dp = ego.v * dt * Math.cos(err);
      const e = Math.abs(laneErrorNearest(w, ego));
      // 보상 모드 'lateral' (MetaDrive driving_reward × lateral_factor): 차선 중앙에서 벗어날수록 진행 보상 감소 (학습 보상 전용)
      const latF = this.opts.reward === 'lateral' && !net.isConnector(ego.route.path) ? clamp(1 - (2 * e) / CONFIG.road.laneWidth, 0, 1) : 1;
      progress += Math.min(ego.v, V_CAP) * dt * Math.cos(err) * latF; this.stats.dist += Math.max(0, dp);
      if (ego.v > 1 && !net.isConnector(ego.route.path)) { this.stats.laneAbs += e; this.stats.laneN++; }
      for (const ev of w.events) {
        if (ev.car !== ego) continue;
        if (ev.type === 'collision') { reason = ev.kind === 'missedturn' ? 'turnmiss' : ev.kind === 'offroad' ? 'offroad' : 'collision'; if (reason === 'turnmiss') this.stats.turnMiss++; }
        else if (ev.type === 'turnDone') this.stats.turns++;
        else if (ev.type === 'centerline') reason = 'wrongway';
        else if (ev.type === 'redlight') reason = 'redlight';
        else if (ev.type === 'turnAbort') {
          // 지시된 회전을 놓침 (회전 차선에 들어가지 않음). 정지 장애물로 차선이 막힌 경우는 면제
          if (L.turnStrict && !this._blockedNear()) { reason = 'turnmiss'; this.stats.turnMiss++; }
          else if (this.nav) this.nav.newTrip(w, ego);
        }
      }
      // 신호 교차로 통과 횟수 (정지선을 넘는 순간, 신호 위반율의 분모)
      if (this.nav) { const ns = nextSignal(w, ego); if (ns && this._sig && this._sig.id === ns.inter.id && this._sig.d > 0 && ns.stopDist <= 0) this.stats.signals++; this._sig = ns ? { id: ns.inter.id, d: ns.stopDist } : null; }
      if (reason) break;
      this.departT = e > 0.75 && !net.isConnector(ego.route.path) && ego.v >= 1 ? this.departT + dt : 0;
      // 유예(도시 레벨, 채점 전용): 내비가 지시한 차선 변경 중(지시 차선 ≠ 현재 차선, 또는 변경 진행 중) 5초, 정지 장애물 우회 중 6초
      let allow = L.departSec;
      if (this.nav) {
        // 변경 상태는 매 스텝 추적하고, 새 차선 중앙 0.3m 안에 안착하면 해제
        const nearL = net.isConnector(ego.route.path) ? ego.route.lane : laneIndexNearest(w, ego);
        if ((this._lane !== undefined && ego.route.lane !== this._lane) || ego.lcDir !== 0) this.lcActive = true;
        else if (this.lcActive && e < 0.3 && ego.route.lane === nearL) this.lcActive = false;
        if (this.lcActive || ego.route.lane !== nearL) allow = 5;
        if (allow < 6 && this.departT > allow - 0.5 && this._blockedNear()) allow = 6;
      }
      this._lane = ego.route.lane;
      if (this.departT > allow) { reason = 'departure'; break; }
      this.wrongT = Math.abs(err) > 100 * DEG && ego.v > 0.5 ? this.wrongT + dt : 0;
      if (this.wrongT > 0.5) { reason = 'wrongway'; break; }
      // 정체: 전문가라면 출발했을 상황에서 3초 정지. 단, 적·황색 신호 정지선 12m 안에서 멈춘 것은 정체가 아니다 (정지선 앞 여유 정지 허용)
      if (ego.v < 1) { if (k === 0) { const ns = this.nav ? nextSignal(w, ego) : null; this._wantsGo = expertAction(w, ego).throttle > 0.15 && !(ns && ns.state !== 'green' && ns.stopDist > -1 && ns.stopDist < 12); } this.stallT = this._wantsGo ? this.stallT + dt : 0; } else this.stallT = 0;
      if (this.stallT > 3) { reason = 'stall'; break; }
      if (this.nav && this.nav.update(w, ego)) { this.stats.arrivals++; this.nav.newTrip(w, ego); }   // 목적지 도달
    }
    this.stats.decisions++;
    return { progress, reason };
  }

  _blockedNear() {
    const w = this.world, ego = this.ego, net = w.network;
    if (net.isConnector(ego.route.path)) return false;
    const path = net.paths[ego.route.path];
    for (const c of w.cars) {
      if (c === ego || !c.alive || !(c.broken || c.v < 0.3) || c.route.path !== ego.route.path || c.route.dir !== ego.route.dir) continue;
      const a = path.ds(ego.s, c.s, ego.route.dir);
      if (a > -8 && a < 35) return true;
    }
    return false;
  }

  summary() { const s = this.stats; return { dist: s.dist, time: this.t, laneErr: s.laneN ? s.laneAbs / s.laneN : null, interventions: s.interventions, turns: s.turns, turnMiss: s.turnMiss, signals: s.signals, arrivals: s.arrivals }; }
}
export { OBS_N };
