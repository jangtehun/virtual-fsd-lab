// 헤드리스 시뮬레이션 검증: 전문가가 모든 차량을 운전할 때 회전·돌발 상황 포함 사고 통계
// 실험용 차량은 실제 내비(GPS 맵매칭 + Radar 기반 차선 계획)와 센서 파이프라인(카메라 제외)을 사용
// 사용: node tests/sim-headless.mjs [초] [시드...]
import { World } from '../src/world/world.js';
import { rng } from '../src/util/math.js';
import { CONFIG } from '../src/config.js';
import { expertAction } from '../src/agents/expert.js';
import { Navigator } from '../src/agents/navigator.js';
import { SensorSuite } from '../src/sensors/sensorSuite.js';

const T = Number(process.argv[2] || 600);
const seeds = process.argv.slice(3).map(Number);
if (!seeds.length) seeds.push(42);
const fakeView = { renderSensorCamera: () => { throw new Error('camera not used'); } };
const img = new Uint8Array(64 * 64 * 3);
const total = {};
const add = (k, n = 1) => { total[k] = (total[k] || 0) + n; };

for (const seed of seeds) {
  const t0 = Date.now();
  rng.setState(seed); const w = new World(seed);
  const nav = new Navigator(), sensors = new SensorSuite();
  nav.newTrip(w, w.ego);
  const dt = CONFIG.sim.dt;
  const reasons = {};
  let maxConnD = 0, egoDist = 0, stopRun = 0, warned = false;
  const respawn = () => { w.spawnCar(w.ego); sensors.reset(); nav.newTrip(w, w.ego); };
  for (let i = 0; i < T / dt; i++) {
    if (i % 2 === 0) {
      const o = sensors.read(w, w.ego, nav, fakeView, dt * 2, img, false);
      nav.plan(w, w.ego, o, 0);
    }
    const a = expertAction(w, w.ego);
    w.ego.controls = { steer: a.steer, throttle: a.throttle, brake: a.brake };
    reasons[a.reason] = (reasons[a.reason] || 0) + 1;
    if (w.ego.v < 0.2) { add('stopSec:' + a.reason, dt); stopRun += dt; if (stopRun > 45 && !warned) { warned = true; console.log(`  [seed ${seed}] 45초 이상 정지 t=${w.time.toFixed(0)} reason=${a.reason}`); } } else { stopRun = 0; warned = false; }
    w.step(dt);
    egoDist += w.ego.v * dt;
    if (w.network.isConnector(w.ego.route.path)) maxConnD = Math.max(maxConnD, Math.abs(w.ego.d));
    let dead = false;
    for (const e of w.events) {
      const who = e.car === w.ego ? 'ego' : 'npc';
      if (e.type === 'collision') {
        const k = `${who}:${e.kind}${e.other && (e.other.dart ? '(dart)' : e.other.broken ? '(broken)' : '')}`;
        add(k);
        if (who === 'ego') { console.log(`  [seed ${seed}] EGO ${k} t=${w.time.toFixed(1)} v=${w.ego.v.toFixed(1)} reason=${a.reason}`); dead = true; }
      } else if (e.type === 'centerline') { add(who + ':centerline'); if (who === 'ego') dead = true; }
      else if (e.type === 'redlight') add(who + ':redlight');
      else if (e.type === 'turnDone') add(who + ':turn-' + e.turn);
      else if (e.type === 'turnAbort') { add(who + ':turnAbort'); if (who === 'ego') nav.newTrip(w, w.ego); }
      else if (e.type === 'hazard') add('hazard:' + e.kind);
    }
    if (dead) respawn();
    if (nav.update(w, w.ego)) { add('ego:tripOk'); nav.newTrip(w, w.ego); }
  }
  add('egoDist', egoDist);
  add('yieldTicks', reasons.yield || 0);
  add('hazardTicks', reasons.hazard || 0);
  console.log(`seed ${seed}: ${T}s sim in ${Date.now() - t0}ms, ego ${egoDist.toFixed(0)}m, max |d| on turn ${maxConnD.toFixed(2)}m, reasons`, reasons);
}
console.log('TOTAL', total);
