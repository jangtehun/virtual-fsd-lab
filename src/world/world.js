// 시뮬레이션 월드: 도로망, 신호, 보행자, 차량(실험용 1대 + NPC), 충돌, 스냅샷
import { CONFIG } from '../config.js';
import { RNG, obbOverlap, obbCircle, wrapAngle } from '../util/math.js';
import { RoadNetwork } from './roadNetwork.js';
import { TrafficLights } from './trafficLights.js';
import { createPedestrians, stepPedestrians } from './pedestrians.js';
import { createVehicle, stepVehicle, carBox } from './vehicle.js';
import { expertAction, planLaneChange, nextSignal, laneGapSafe, requestLaneChange, scanObstacles } from '../agents/expert.js';
import { pendingTurn, onConnector } from '../agents/route.js';

const STYLE_KEYS = ['safe', 'normal', 'fast'];
let sharedNetwork = null;

export class World {
  // opts (자가진화 커리큘럼용, 기본값 = 기존 도시 월드 그대로):
  //  network: 다른 도로망(극악 코스 등), npcCount / pedCount: 교통량, hazards: false면 돌발 상황 끔,
  //  controlOverride(world, dt): NPC 제어 계산 직후 호출 (급정거·끼어들기 시나리오)
  constructor(seed = CONFIG.sim.seed, opts = {}) {
    this.opts = opts;
    if (opts.network) this.network = opts.network;
    else { if (!sharedNetwork) sharedNetwork = new RoadNetwork(); this.network = sharedNetwork; }
    this.npcController = null; // { computeAll(world, npcs) } - 없으면 전문가가 운전
    this.reset(seed);
  }

  reset(seed) {
    this.seed = seed;
    this.rng = new RNG(seed);
    this.time = 0;
    this.lights = new TrafficLights(this.network, this.rng, this.opts.lightTiming);
    this.peds = this.opts.pedCount === 0 || !this.network.crosswalks.length ? [] : createPedestrians(this.network, this.rng, this.opts.pedCount);
    this.cars = [];
    this.events = [];
    // 롱테일 돌발 상황 상태 (스냅샷에 포함)
    this.hazards = { nextBroken: CONFIG.hazards.brokenCar.interval * this.rng.range(0.4, 1.0), dartCooldown: 0, triggered: [], nextPedId: 20000 };
    this.ego = createVehicle('ego', { cruise: 11.5, headway: 1.5, minGap: 3, color: 0xffffff });
    this.cars.push(this.ego);
    for (let i = 0; i < (this.opts.npcCount ?? CONFIG.npc.count); i++) {
      const style = STYLE_KEYS[i % 3];
      const st = CONFIG.npc.styles[style];
      const car = createVehicle('npc', {
        style, cruise: st.cruise * this.rng.range(0.92, 1.08), headway: st.headway, minGap: st.minGap,
      });
      this.cars.push(car);
    }
    for (const c of this.cars) this.spawnCar(c);
  }

  // 빈 위치에 차량 배치. opts: {offset, headingErr, speed, avoidEgo}
  spawnCar(car, opts = {}) {
    const net = this.network;
    for (let attempt = 0; attempt < 200; attempt++) {
      const pathId = this.rng.int(net.paths.length);
      const path = net.paths[pathId];
      const dir = this.rng.chance(0.5) ? 1 : -1;
      const lane = this.rng.int(net.lanes ?? CONFIG.road.lanesPerDirection);
      const s = this.rng.range(0, path.length);
      const off = net.laneOffset(dir, lane);
      const pt = path.pointAt(s, off);
      if (net.nearIntersection(pt.x, pt.z, 22)) continue;
      let free = true;
      for (const o of this.cars) {
        if (o === car || !o.alive) continue;
        if (Math.hypot(o.x - pt.x, o.z - pt.z) < (attempt < 150 ? 25 : 12)) { free = false; break; }
      }
      if (!free) continue;
      const lat = opts.offset || 0;
      const p2 = path.pointAt(s, off + dir * lat);
      car.x = p2.x; car.z = p2.z;
      car.h = wrapAngle((dir > 0 ? pt.heading : pt.heading + Math.PI) + (opts.headingErr || 0));
      car.route = { path: pathId, dir, lane };
      car.refOffset = off; car.lcDir = 0;
      car.v = opts.speed !== undefined ? opts.speed : this.rng.range(0.3, 0.7) * car.cruise;
      car.steerAngle = 0; car.accel = 0; car.yawRate = 0; car.latAccel = 0;
      car.controls = { steer: 0, throttle: 0, brake: 0 };
      car.alive = true; car.respawnTimer = 0; car.stopTimer = 0;
      car.idx = -1; car._prevStop = undefined;
      car.plan = null; car.planInter = -1; car.lcPending = null; car.blinker = 0;
      this.updateProjection(car);
      return true;
    }
    return false;
  }

  updateProjection(car) {
    const path = this.network.path(car.route.path);
    const pr = path.project(car.x, car.z, car.idx, 30);
    car.s = pr.s; car.d = pr.d; car.idx = pr.idx;
  }

  // 한 물리 스텝. ego.controls는 호출 전에 외부(Lab)에서 설정되어야 한다.
  step(dt) {
    this.time += dt;
    this.events.length = 0;
    this.lights.step(dt);
    stepPedestrians(this, dt);
    const net = this.network;
    if (CONFIG.hazards.enabled && this.opts.hazards !== false) this._stepHazards(dt);

    // 플래너 상태: 대기 중 차선 변경 실행, 기준 오프셋 이동, 회전 경로 전환, 방향지시등
    for (const car of this.cars) {
      if (!car.alive || car.broken) continue;
      if (car.lcPending) {
        const lp = car.lcPending;
        lp.t -= dt;
        if (onConnector(this, car)) car.lcPending = null;
        else if (lp.t <= 0) {
          // NPC/전문가는 실행 직전에 간격을 다시 확인 (실험용 차량은 내비가 Radar로 확인 후 요청)
          if (car.kind === 'ego' || laneGapSafe(this, car, lp.lane)) { car.route.lane = lp.lane; car.lcDir = lp.dir; car.lcPending = null; }
          else if (lp.t < -5) car.lcPending = null;
        }
      }
      const target = onConnector(this, car) ? 0 : net.laneOffset(car.route.dir, car.route.lane);
      const diff = target - car.refOffset;
      const stepOff = 1.1 * dt;
      if (Math.abs(diff) <= stepOff) { car.refOffset = target; car.lcDir = 0; }
      else car.refOffset += Math.sign(diff) * stepOff;
      this._advanceRoute(car);
      this._updateBlinker(car);
    }

    // NPC 제어: 학습된 공통 모델(있으면) 또는 전문가
    const npcs = this.cars.filter((c) => c.kind === 'npc' && c.alive && !c.broken);
    for (const c of npcs) { if (c.scripted) continue; this._planNpcTurn(c); this._npcLanePlanner(c); planLaneChange(this, c, CONFIG.npc.laneChangeProb); }   // scripted: 시나리오가 차선·가감속을 지정
    if (this.npcController && this.npcController.active) this.npcController.computeAll(this, npcs, dt);
    else for (const c of npcs) { const a = expertAction(this, c); c.controls = { steer: a.steer, throttle: a.throttle, brake: a.brake }; c.driver = 'expert'; }
    if (this.opts.controlOverride) this.opts.controlOverride(this, dt);

    for (const car of this.cars) {
      if (car.replay) { car.replay(this.time); continue; }   // 외부 궤적 재생 차량 (물리 대신 기록된 위치·속도)
      if (!car.alive) {
        car.respawnTimer -= dt;
        if (car.kind === 'npc' && car.respawnTimer <= 0) this.spawnCar(car);
        continue;
      }
      if (car.broken) { car.v = 0; car.accel = 0; car.yawRate = 0; continue; }
      stepVehicle(car, dt);
      this.updateProjection(car);
    }
    this._checkSignals();
    this._checkCollisions();
    this._checkStuck(dt);
  }

  // ------------------------------------------------------- 교차로 회전 ----
  // 루프 경로 → 회전 경로 → 진출 루프 경로 전환 (차량의 경로 기록만 바꿈. 실제 움직임은 제어 출력이 결정)
  _advanceRoute(car) {
    const net = this.network;
    if (onConnector(this, car)) {
      const conn = net.path(car.route.path);
      if (car.s >= conn.arcLen) {
        const ex = conn.exit;
        car.route = { path: ex.path, dir: ex.dir, lane: ex.lane };
        car.refOffset = net.laneOffset(ex.dir, ex.lane);
        car.idx = -1; car.lcDir = 0; car.plan = null; car._prevStop = undefined;
        this.updateProjection(car);
        this.events.push({ type: 'turnDone', car, turn: conn.turn });
      }
      return;
    }
    const pt = pendingTurn(this, car);
    if (!pt) {
      if (car.plan && car.plan.conn >= 0) { car.plan = null; this.events.push({ type: 'turnAbort', car }); }
      return;
    }
    if (pt.toStart > 0.3) {
      // 회전 직전까지 회전 차선이 아니면 회전 취소 (직진)
      if (pt.toStart < CONFIG.turns.abortDist && car.route.lane !== pt.conn.entry.lane) {
        car.plan = null; this.events.push({ type: 'turnAbort', car });
      }
      return;
    }
    if (pt.toStart < -6 || car.route.lane !== pt.conn.entry.lane) { car.plan = null; this.events.push({ type: 'turnAbort', car }); return; }
    car.route = { path: pt.conn.id, dir: 1, lane: 0 };
    car.refOffset = 0; car.lcDir = 0; car.lcPending = null; car.idx = -1;
    this.updateProjection(car);
  }

  _updateBlinker(car) {
    if (car.broken) { car.blinker = 2; return; }
    let b = 0;
    if (car.lcPending) b = car.lcPending.dir;
    else if (car.lcDir !== 0) b = car.lcDir;
    else if (onConnector(this, car)) b = this.network.path(car.route.path).turn === 'right' ? 1 : -1;
    else {
      const pt = pendingTurn(this, car);
      if (pt && pt.toStart < Math.max(car.v * CONFIG.turns.blinkerLead, CONFIG.turns.blinkerMinDist)) b = car.plan.turn === 'right' ? 1 : -1;
    }
    car.blinker = b;
  }

  // 다음 교차로에 접근하면 NPC가 직진/좌회전/우회전을 결정 (회전 시 해당 차선으로 미리 이동)
  _planNpcTurn(car) {
    if (car.plan || onConnector(this, car)) return;
    const sig = nextSignal(this, car);
    if (!sig || sig.toCenter < 55 || sig.toCenter > 110 || car.planInter === sig.inter.id) return;
    car.planInter = sig.inter.id;
    if (!this.rng.chance(CONFIG.turns.npcTurnProb)) return;
    const turn = this.rng.chance(0.5) ? 'left' : 'right';
    const conn = this.network.findConnector(sig.inter.id, car.route.path, car.route.dir, turn);
    if (conn) car.plan = { conn: conn.id, turn, inter: sig.inter.id };
  }
  // NPC 차선 플래너: 회전 차선 준비, 고장 차량 회피 (특권 정보로 간격 확인)
  _npcLanePlanner(car) {
    if (car.lcPending || car.lcDir !== 0 || onConnector(this, car)) return;
    const pt = pendingTurn(this, car);
    if (pt && car.route.lane !== pt.conn.entry.lane) {
      const target = car.route.lane + Math.sign(pt.conn.entry.lane - car.route.lane);
      if (laneGapSafe(this, car, target)) requestLaneChange(car, target);
      return;
    }
    if (!this._broken) return;
    const b = this._broken;
    if (b.route.path !== car.route.path || b.route.dir !== car.route.dir || b.route.lane !== car.route.lane) return;
    const path = this.network.paths[car.route.path];
    const a = path.ds(car.s, b.s, car.route.dir);
    if (a < 4 || a > 45) return;
    const nL = CONFIG.road.lanesPerDirection;
    const target = car.route.lane > 0 ? car.route.lane - 1 : car.route.lane < nL - 1 ? car.route.lane + 1 : -1;
    if (target >= 0 && laneGapSafe(this, car, target)) { if (car.plan) car.plan = null; requestLaneChange(car, target); }
  }

  // ------------------------------------------------- 롱테일 돌발 상황 ----
  get _broken() { return this.cars.find((c) => c.broken && c.alive) || null; }

  _stepHazards(dt) {
    const H = CONFIG.hazards, hz = this.hazards, ego = this.ego;
    const net = this.network;
    hz.dartCooldown -= dt;
    // 고장 차량 제거: 자차가 충분히 지나갔거나 수명 초과
    const broken = this._broken;
    if (broken) {
      broken.life -= dt;
      let passed = false;
      if (ego.alive && !onConnector(this, ego) && ego.route.path === broken.route.path && ego.route.dir === broken.route.dir) {
        passed = net.paths[ego.route.path].ds(ego.s, broken.s, ego.route.dir) < -25;
      }
      if (passed || broken.life <= 0) this.cars.splice(this.cars.indexOf(broken), 1);
    } else if (H.brokenCar.enabled && this.opts.broken !== false && ego.alive) {
      hz.nextBroken -= dt;
      if (hz.nextBroken <= 0) {
        if (this._spawnBroken()) hz.nextBroken = H.brokenCar.interval * this.rng.range(0.6, 1.4);
        else hz.nextBroken = 1.0;
      }
    }
    if (H.dartPed.enabled && this.opts.dart !== false && ego.alive && hz.dartCooldown <= 0 && ego.v > 4 && !onConnector(this, ego)) this._maybeDartPed();
    // 다 건넌 돌발 보행자 제거
    for (let i = this.peds.length - 1; i >= 0; i--) if (this.peds[i].done) this.peds.splice(i, 1);
  }

  // 자차 전방 차로에 비상등을 켠 고장 차량 배치
  _spawnBroken() {
    const B = CONFIG.hazards.brokenCar, ego = this.ego, net = this.network;
    if (onConnector(this, ego) || ego.v < 3) return false;
    const path = net.paths[ego.route.path], dir = ego.route.dir;
    const pt = pendingTurn(this, ego);
    const ahead = this.rng.range(B.aheadMin, B.aheadMax);
    if (pt && pt.toStart < ahead + 20) return false;
    const s = path.wrapS(ego.s + dir * ahead);
    const lane = this.rng.chance(B.sameLaneProb) ? ego.route.lane : (ego.route.lane === 0 ? 1 : 0);
    const off = net.laneOffset(dir, lane) + dir * (lane === CONFIG.road.lanesPerDirection - 1 ? 0.3 : 0);
    const p = path.pointAt(s, off);
    if (net.nearIntersection(p.x, p.z, 32)) return false;
    if (path.crosswalks.some((c) => Math.abs(path.ds(c.s, s)) < 15)) return false;
    for (const o of this.cars) if (o.alive && Math.hypot(o.x - p.x, o.z - p.z) < 14) return false;
    const car = createVehicle('npc', { style: 'normal', cruise: 0, headway: 1.5, minGap: 3 });
    Object.assign(car, {
      x: p.x, z: p.z, h: dir > 0 ? p.heading : p.heading + Math.PI, v: 0, broken: true, blinker: 2, life: B.maxLife,
      route: { path: path.id, dir, lane }, refOffset: off, controls: { steer: 0, throttle: 0, brake: 1 }, driver: 'broken',
    });
    this.updateProjection(car);
    this.cars.push(car);
    this.events.push({ type: 'hazard', kind: 'broken', car });
    return true;
  }

  // 사각지대 보행자 돌발 횡단: 무신호 횡단보도 부근 또는 정차 차량 앞에서 갑자기 차도로 진입
  _maybeDartPed() {
    const D = CONFIG.hazards.dartPed, ego = this.ego, net = this.network, hz = this.hazards;
    const path = net.paths[ego.route.path], dir = ego.route.dir;
    const lead = Math.max(14, ego.v * D.leadSec);
    // 1) 무신호 횡단보도 접근
    for (const { s, cw } of path.crosswalks) {
      if (cw.inter) continue;
      const a = path.ds(ego.s, s, dir);
      const key = 'cw' + cw.id;
      if (a > lead + 6 || a < lead - 4) { if (a < -10 || a > 60) hz.triggered = hz.triggered.filter((k) => k !== key); continue; }
      if (hz.triggered.includes(key)) continue;
      hz.triggered.push(key);
      if (this.rng.chance(D.crosswalkProb)) {
        const side = dir; // 자차 진행 방향 오른쪽 보도에서 출발
        this._spawnDart(path, path.wrapS(s + this.rng.range(-1.5, 1.5)), side * (net.edge + 0.6), -side, 'crosswalk');
        return;
      }
    }
    // 2) 정차(고장) 차량 앞에서 튀어나옴 — 자차가 옆 차로로 지나갈 때
    const b = this._broken;
    if (b && b.route.path === ego.route.path && b.route.dir === dir && b.route.lane !== ego.route.lane) {
      const a = path.ds(ego.s, b.s, dir);
      const key = 'bc' + b.id;
      if (a < lead + 6 && a > lead - 6 && !hz.triggered.includes(key)) {
        hz.triggered.push(key);
        if (this.rng.chance(D.behindCarProb)) {
          const sP = path.wrapS(b.s + dir * (b.hl + 1.0));
          const dStart = b.refOffset;            // 고장 차량 차로에서 출발 → 자차 차로로 진입
          const toward = Math.sign(net.laneOffset(dir, ego.route.lane) - dStart);
          this._spawnDart(path, sP, dStart, toward, 'behindCar');
        }
      }
    }
  }
  _spawnDart(path, s, d0, sideDir, why) {
    const p = path.pointAt(s);
    const ped = {
      id: this.hazards.nextPedId++, cw: -1, dart: true, path: path.id, s, side: 1, state: 'cross', d: d0, u: 0,
      dirD: sideDir, speed: CONFIG.hazards.dartPed.speed, waitTimer: 0, x: 0, z: 0, vx: 0, vz: 0, phase: 0,
      tx: p.tx, tz: p.tz, ox: p.x, oz: p.z, why,
    };
    ped.x = p.x - p.tz * d0; ped.z = p.z + p.tx * d0;
    this.peds.push(ped);
    this.hazards.dartCooldown = CONFIG.hazards.dartPed.cooldown;
    this.events.push({ type: 'hazard', kind: 'dart', ped, why });
  }

  _checkSignals() {
    for (const car of this.cars) {
      if (!car.alive) continue;
      const sig = nextSignal(this, car);
      const cur = sig ? sig.stopDist + car.hl : undefined; // 차량 중심 기준
      if (sig && car._prevStop !== undefined && car._prevStop > 0 && cur <= 0 && car._prevSig === sig.inter.id) {
        if (sig.state === 'red') this.events.push({ type: 'redlight', car });
      }
      car._prevStop = cur; car._prevSig = sig ? sig.inter.id : -1;
    }
  }

  _checkCollisions() {
    const net = this.network;
    const m = CONFIG.vehicle.collisionMargin;
    const cars = this.cars;
    for (let i = 0; i < cars.length; i++) {
      const a = cars[i];
      if (!a.alive) continue;
      // 차량 간 충돌
      for (let j = i + 1; j < cars.length; j++) {
        const b = cars[j];
        if (!b.alive) continue;
        const dx = a.x - b.x, dz = a.z - b.z;
        if (dx * dx + dz * dz > 36) continue;
        if (obbOverlap(carBox(a, m), carBox(b, m))) {
          this.events.push({ type: 'collision', car: a, other: b, kind: 'vehicle' });
          this.events.push({ type: 'collision', car: b, other: a, kind: 'vehicle' });
        }
      }
      // 보행자 충돌
      for (const p of this.peds) {
        const dx = a.x - p.x, dz = a.z - p.z;
        if (dx * dx + dz * dz > 16) continue;
        if (obbCircle(carBox(a, m), p.x, p.z, CONFIG.pedestrians.radius)) {
          this.events.push({ type: 'collision', car: a, other: p, kind: 'pedestrian' });
        }
      }
      if (a.broken) continue;
      // 회전 중: 회전 경로에서 크게 벗어나면 회전 경로 이탈, 포장면 밖이면 도로 이탈
      if (net.isConnector(a.route.path)) {
        const conn = net.path(a.route.path);
        if (!net.onPavement(a.x, a.z, net.intersections[conn.inter], 0.3)) this.events.push({ type: 'collision', car: a, other: null, kind: 'offroad' });
        else if (Math.abs(a.d) > 3.5) this.events.push({ type: 'collision', car: a, other: null, kind: 'missedturn' });
        continue;
      }
      // 도로 이탈(연석 충돌) / 중앙선 침범
      const absd = Math.abs(a.d);
      if ((absd > net.edge - 0.3 && !net.insideOtherRoad(a.route.path, a.x, a.z, -0.5)) || absd > net.edge + 6) {
        this.events.push({ type: 'collision', car: a, other: null, kind: 'offroad' });
      } else if (a.d * a.route.dir < -0.3 && !net.nearIntersection(a.x, a.z, net.boxHalf + 1)) {
        this.events.push({ type: 'centerline', car: a });
      }
    }
    // NPC 처리: 충돌 시 제거 후 리스폰 대기
    for (const e of this.events) {
      if ((e.type === 'collision' || e.type === 'centerline') && e.car.kind === 'npc' && e.car.alive && !e.car.broken) {
        e.car.alive = false;
        e.car.respawnTimer = CONFIG.npc.respawnDelay;
        e.car.x = 1e5; e.car.z = 1e5;
      }
    }
  }

  _checkStuck(dt) {
    for (const c of this.cars) {
      if (c.kind !== 'npc' || !c.alive || c.broken) continue;
      c.stopTimer = c.v < 0.3 ? c.stopTimer + dt : 0;
      if (c.stopTimer > 40) { c.alive = false; c.respawnTimer = 0.1; c.x = 1e5; c.z = 1e5; }
    }
  }

  // ---------------------------------------------------- 스냅샷 / 복원 ----
  snapshot() {
    return {
      time: this.time, seed: this.seed, rng: this.rng.getState(),
      lights: this.lights.getState(),
      hazards: structuredClone(this.hazards),
      peds: structuredClone(this.peds),
      cars: this.cars.map((c) => structuredClone(c)),
      dart: this.dart ? structuredClone(this.dart) : null,   // DART 외란·복귀 상태 (수집 모드)
    };
  }
  restore(snap) {
    this.time = snap.time;
    this.rng.setState(snap.rng);
    this.lights.setState(snap.lights);
    this.hazards = structuredClone(snap.hazards);
    this.peds = structuredClone(snap.peds);
    const cars = snap.cars.map((c) => structuredClone(c));
    this.cars = cars;
    this.ego = cars.find((c) => c.kind === 'ego');
    this.dart = snap.dart ? structuredClone(snap.dart) : null;
    this.events = [];
  }
}
