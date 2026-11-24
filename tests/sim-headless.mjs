// 헤드리스 시뮬레이션 검증: 전문가가 모든 차량을 운전할 때 충돌/이탈/신호위반 통계
import { World } from '../src/world/world.js';
import { CONFIG } from '../src/config.js';
import { expertAction } from '../src/agents/expert.js';

const t0 = Date.now();
const w = new World(42);
const net = w.network;
console.log('paths', net.paths.map(p => [p.name, p.n, p.length.toFixed(1)]));
console.log('intersections', net.intersections.map(i => [i.x.toFixed(1), i.z.toFixed(1)]));
console.log('crosswalks', net.crosswalks.length, 'curbSegs', net.curbSegments.length, 'buildings', net.buildings.length);
const dt = CONFIG.sim.dt;
const stats = { collision: 0, offroad: 0, ped: 0, red: 0, center: 0, egoDist: 0 };
const reasons = {};
const T = Number(process.argv[2] || 600);
for (let i = 0; i < T / dt; i++) {
  const a = expertAction(w, w.ego);
  w.ego.controls = { steer: a.steer, throttle: a.throttle, brake: a.brake };
  reasons[a.reason] = (reasons[a.reason] || 0) + 1;
  w.step(dt);
  stats.egoDist += w.ego.v * dt;
  for (const e of w.events) {
    if (e.type === 'collision') {
      if (e.kind === 'offroad') stats.offroad++; else if (e.kind === 'pedestrian') stats.ped++; else stats.collision++;
      if (e.car === w.ego) { console.log('EGO event', e.kind, 't=', w.time.toFixed(1), 'v', w.ego.v.toFixed(1), 'd', w.ego.d.toFixed(2)); w.spawnCar(w.ego); }
    }
    if (e.type === 'redlight') stats.red++;
    if (e.type === 'centerline') { stats.center++; if (e.car === w.ego) w.spawnCar(w.ego); }
  }
}
const avgV = w.cars.reduce((s, c) => s + c.v, 0) / w.cars.length;
console.log('sim', T, 's in', Date.now() - t0, 'ms', stats, 'avgV', avgV.toFixed(2), reasons);
