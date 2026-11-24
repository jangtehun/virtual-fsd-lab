// 시뮬레이션 월드: 도로망, 신호, 보행자, 차량(실험용 1대 + NPC), 충돌, 스냅샷
import { CONFIG } from '../config.js';
import { RNG, obbOverlap, obbCircle, wrapAngle } from '../util/math.js';
import { RoadNetwork } from './roadNetwork.js';
import { TrafficLights } from './trafficLights.js';
import { createPedestrians, stepPedestrians } from './pedestrians.js';
import { createVehicle, stepVehicle, carBox } from './vehicle.js';
import { expertAction, planLaneChange, nextSignal } from '../agents/expert.js';

const STYLE_KEYS = ['safe', 'normal', 'fast'];
let sharedNetwork = null;

export class World {
  constructor(seed = CONFIG.sim.seed) {
    if (!sharedNetwork) sharedNetwork = new RoadNetwork();
    this.network = sharedNetwork;
    this.npcController = null; // { computeAll(world, npcs) } - 없으면 전문가가 운전
    this.reset(seed);
  }

  reset(seed) {
    this.seed = seed;
    this.rng = new RNG(seed);
    this.time = 0;
    this.lights = new TrafficLights(this.network, this.rng);
    this.peds = createPedestrians(this.network, this.rng);
    this.cars = [];
    this.events = [];
    this.ego = createVehicle('ego', { cruise: 11.5, headway: 1.5, minGap: 3, color: 0xffffff });
    this.cars.push(this.ego);
    for (let i = 0; i < CONFIG.npc.count; i++) {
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
      const lane = this.rng.int(CONFIG.road.lanesPerDirection);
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
      this.updateProjection(car);
      return true;
    }
    return false;
  }

  updateProjection(car) {
    const path = this.network.paths[car.route.path];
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

    // 플래너 상태: 차선 변경 기준 오프셋을 부드럽게 이동
    for (const car of this.cars) {
      if (!car.alive) continue;
      const target = net.laneOffset(car.route.dir, car.route.lane);
      const diff = target - car.refOffset;
      const stepOff = 1.1 * dt;
      if (Math.abs(diff) <= stepOff) { car.refOffset = target; car.lcDir = 0; }
      else car.refOffset += Math.sign(diff) * stepOff;
    }

    // NPC 제어: 학습된 공통 모델(있으면) 또는 전문가
    const npcs = this.cars.filter((c) => c.kind === 'npc' && c.alive);
    for (const c of npcs) planLaneChange(this, c, CONFIG.npc.laneChangeProb);
    if (this.npcController && this.npcController.active) this.npcController.computeAll(this, npcs, dt);
    else for (const c of npcs) { const a = expertAction(this, c); c.controls = { steer: a.steer, throttle: a.throttle, brake: a.brake }; c.driver = 'expert'; }

    for (const car of this.cars) {
      if (!car.alive) {
        car.respawnTimer -= dt;
        if (car.kind === 'npc' && car.respawnTimer <= 0) this.spawnCar(car);
        continue;
      }
      stepVehicle(car, dt);
      this.updateProjection(car);
    }
    this._checkSignals();
    this._checkCollisions();
    this._checkStuck(dt);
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
      if ((e.type === 'collision' || e.type === 'centerline') && e.car.kind === 'npc' && e.car.alive) {
        e.car.alive = false;
        e.car.respawnTimer = CONFIG.npc.respawnDelay;
        e.car.x = 1e5; e.car.z = 1e5;
      }
    }
  }

  _checkStuck(dt) {
    for (const c of this.cars) {
      if (c.kind !== 'npc' || !c.alive) continue;
      c.stopTimer = c.v < 0.3 ? c.stopTimer + dt : 0;
      if (c.stopTimer > 40) { c.alive = false; c.respawnTimer = 0.1; c.x = 1e5; c.z = 1e5; }
    }
  }

  // ---------------------------------------------------- 스냅샷 / 복원 ----
  snapshot() {
    return {
      time: this.time, seed: this.seed, rng: this.rng.getState(),
      lights: this.lights.getState(),
      peds: structuredClone(this.peds),
      cars: this.cars.map((c) => structuredClone(c)),
    };
  }
  restore(snap) {
    this.time = snap.time;
    this.rng.setState(snap.rng);
    this.lights.setState(snap.lights);
    this.peds = structuredClone(snap.peds);
    const cars = snap.cars.map((c) => structuredClone(c));
    this.cars = cars;
    this.ego = cars.find((c) => c.kind === 'ego');
    this.events = [];
  }
}
