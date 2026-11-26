// 하이브리드 횡방향 제어기 게인 조정/검증 (Node 헤드리스)
//  전문가 종방향 + hybridSteer(인지 정답값 + 가우시안 노이즈, 15Hz 샘플·1틱 지연 = 신경망 추론을 흉내)
//  회전 구간은 전문가 조향을 end2end 대역으로 사용 (turnBlend)
// 사용: node tests/hybrid-tune.mjs [시뮬 초] [차선 노이즈 m] [곡률 노이즈]
import { rng } from '../src/util/math.js';
import { World } from '../src/world/world.js';
import { CONFIG } from '../src/config.js';
import { expertAction, planLaneChange, extractPerceptionLabels } from '../src/agents/expert.js';
import { Navigator } from '../src/agents/navigator.js';
import { hybridSteer, newLateralState, turnBlend } from '../src/sim/lateralController.js';

const SEC = Number(process.argv[2] || 300), LN = Number(process.argv[3] ?? 0.0), CN = Number(process.argv[4] ?? 0.0);
const GRID = process.env.GRID === '1';
function run(seed, opt = {}) {
  Object.assign(CONFIG.control, opt);
  rng.setState(seed); const w = new World(seed), nav = new Navigator(); nav.newTrip(w, w.ego);
  const dt = CONFIG.sim.dt, every = Math.round(1 / dt / CONFIG.sensors.sensorHz);
  let st = newLateralState(), pend = null, held = null, s = 0, t = 0, dist = 0, osc = 0, prevSteer = 0, ev = { collision: 0, offroad: 0, lane: 0 }, inDep = false, turns = 0;
  for (let i = 0; i < SEC / dt; i++) {
    planLaneChange(w, w.ego, CONFIG.npc.laneChangeProb * 0.6);
    const a = expertAction(w, w.ego), e = w.ego;
    nav.routeInfo(w, { x: e.x, z: e.z }, e.h);
    if (i % every === 0) {
      held = pend;   // 1틱 지연
      const p = extractPerceptionLabels(w, e, a.obstacles);
      const S = 1.5 * CONFIG.road.laneWidth * 0.5;
      pend = { lane: p[0] + (rng.gauss() * LN) / S, curv: p[1] + rng.gauss() * CN, t: w.time };
    }
    let steer = a.steer;
    if (held) {
      const hs = hybridSteer(st, held.lane, held.curv, e.v, held.t);
      const b = turnBlend(nav);
      steer = (1 - b) * hs + b * a.steer;
      if (b > 0.5) turns++;
    }
    osc += Math.abs(steer - prevSteer); prevSteer = steer;
    e.controls = { steer, throttle: a.throttle, brake: a.brake };
    w.step(dt); dist += e.v * dt;
    const err = Math.abs(e.d - e.refOffset);
    if (e.v > 1 && e.lcDir === 0 && !w.network.isConnector(e.route.path)) { s += Math.min(2, err) * dt; t += dt; }
    if (!inDep && err > 1.3 && e.lcDir === 0 && !w.network.isConnector(e.route.path)) { inDep = true; ev.lane++; } else if (inDep && err < 0.8) inDep = false;
    for (const x of w.events) if (x.car === e && (x.type === 'collision' || x.type === 'offroad')) { ev[x.type]++; w.spawnCar(e); nav.newTrip(w, e); st = newLateralState(); pend = held = null; }
    if (nav.update(w, e)) nav.newTrip(w, e);
  }
  return { km: dist / 1000, laneErr: (s / t) * 100, osc: osc / (dist / 1000), ...ev, turns };
}
if (GRID) {
  for (const wn of (process.env.WN || "0.6,0.9,1.2,1.6").split(",").map(Number)) for (const z of (process.env.Z || "0.7,0.9,1.2").split(",").map(Number)) for (const ff of (process.env.FF || "1").split(",").map(Number)) {
    const r = [11].map((sd) => run(sd, { omegaN: wn, zeta: z, ffGain: ff }));
    const m = (k) => r.reduce((a, x) => a + x[k], 0) / r.length;
    console.log(`ωn ${wn} ζ ${z} ff ${ff}: 차선오차 ${m('laneErr').toFixed(1)}cm 조향변화/km ${m('osc').toFixed(0)} 이탈 ${m('lane')} 도로이탈 ${m('offroad')} 충돌 ${m('collision')}`);
  }
} else {
  for (const sd of [11, 23, 37]) { const r = run(sd); console.log(`seed ${sd}: ${r.km.toFixed(2)}km 차선오차 ${r.laneErr.toFixed(1)}cm 조향변화/km ${r.osc.toFixed(0)} 차선이탈 ${r.lane} 도로이탈 ${r.offroad} 충돌 ${r.collision} 회전틱 ${r.turns}`); }
}
