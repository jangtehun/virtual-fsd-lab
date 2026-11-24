// 스냅샷/복원 검증: 회전 중(회전 경로·방향지시등), 고장 차량, 돌발 보행자 상태에서
// World.snapshot() + Navigator.getState() → N스텝 진행 기록 → restore → 같은 N스텝 재실행 → 완전히 같은지 비교
import { rng } from '../src/util/math.js';
import { World } from '../src/world/world.js';
import { CONFIG } from '../src/config.js';
import { expertAction } from '../src/agents/expert.js';
import { Navigator } from '../src/agents/navigator.js';
import { SensorSuite } from '../src/sensors/sensorSuite.js';

const dt = CONFIG.sim.dt, img = new Uint8Array(64 * 64 * 3);
rng.setState(5);
const w = new World(5), nav = new Navigator(), sensors = new SensorSuite();
nav.newTrip(w, w.ego);
const stepAll = (i) => {
  if (i % 2 === 0) { const o = sensors.read(w, w.ego, nav, null, dt * 2, img, false); nav.plan(w, w.ego, o, 0); }
  const a = expertAction(w, w.ego);
  w.ego.controls = { steer: a.steer, throttle: a.throttle, brake: a.brake };
  w.step(dt);
  for (const e of w.events) if (e.car === w.ego && e.type === 'collision') { w.spawnCar(w.ego); sensors.reset(); nav.newTrip(w, w.ego); }
  if (nav.update(w, w.ego)) nav.newTrip(w, w.ego);
};
const state = () => JSON.stringify({
  t: w.time.toFixed(6),
  cars: w.cars.map((c) => [c.id, c.x.toFixed(6), c.z.toFixed(6), c.v.toFixed(6), c.route, c.plan, c.blinker, c.broken, c.lcPending]),
  peds: w.peds.map((p) => [p.id, p.x.toFixed(6), p.z.toFixed(6), p.state, !!p.dart]),
  hz: w.hazards, nav: [nav.leg, nav.turnCmd, nav.command],
});
const conds = {
  '실험용 차량 회전 중 (회전 경로 + 방향지시등)': () => w.network.isConnector(w.ego.route.path) && w.ego.blinker !== 0,
  '고장 정차 차량(비상등) 존재': () => w.cars.some((c) => c.broken),
  '돌발 보행자 횡단 중': () => w.peds.some((p) => p.dart),
};
let i = 0, fails = 0;
for (const [name, cond] of Object.entries(conds)) {
  while (!cond() && i < 60000) stepAll(i++);
  if (!cond()) { console.log(`  [건너뜀] ${name}: 시뮬레이션 중 발생하지 않음`); continue; }
  const snap = w.snapshot(), navSt = nav.getState(), rngSt = rng.getState(), sensSt = structuredClone({ b: sensors.gpsBias, h: sensors.hist });
  const i0 = i, trace1 = [];
  for (let k = 0; k < 300; k++) { stepAll(i0 + k); trace1.push(state()); }
  w.restore(snap); nav.setState(navSt); rng.setState(rngSt); sensors.gpsBias = sensSt.b; sensors.hist = sensSt.h;
  const trace2 = [];
  for (let k = 0; k < 300; k++) { stepAll(i0 + k); trace2.push(state()); }
  const firstDiff = trace1.findIndex((s, k) => s !== trace2[k]);
  const extra = name.startsWith('실험용') ? `ego 회전 경로 id ${snap.cars.find((c) => c.kind === 'ego').route.path}, 방향지시등 ${snap.cars.find((c) => c.kind === 'ego').blinker}` :
    name.startsWith('고장') ? `고장 차량 ${snap.cars.filter((c) => c.broken).length}대 (비상등 ${snap.cars.find((c) => c.broken).blinker})` : `돌발 보행자 ${snap.peds.filter((p) => p.dart).length}명`;
  if (firstDiff < 0) console.log(`  [통과] ${name} @t=${snap.time.toFixed(1)}s — ${extra}, 300스텝(10초) 재실행 결과 완전 일치`);
  else { fails++; console.log(`  [실패] ${name}: ${firstDiff}스텝에서 불일치`); }
  i = i0 + 300;
}
console.log(fails ? `실패 ${fails}건` : '스냅샷/복원 검증 통과');
process.exit(fails ? 1 : 0);
