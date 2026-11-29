// 전문가-학생 정보 비대칭 측정 (학습 없음 · 저장 모델 결정론 주행 · 난수 소비 없는 기하 계산만)
//  L3 후보가 학습 시드 범위 도로(L3·L5, 시드 1000~1029)를 주행하는 동안, 매 결정에서 전문가 감속을 결정한 대상(신호·차량·보행자)이
//  그 순간 학생 센서에 보였는지 센다. 센서 함수는 호출하지 않는다(환경 난수 소비 → 궤적이 바뀜). 같은 기하를 잡음 없이 다시 계산한다.
//   신호: lightSensor와 같은 조건(거리 1~120m, 전방, 수평 ±12°, 램프 정면, 켜진 램프 앙각 0~15°) — 해당 교차로·같은 도로의 정면 램프
//   차량·보행자: 레이더 관측(거리 ≤60m · 방위 ±60° 안에서 가까운 순 2개만 관측에 들어감) / LiDAR(40m 안, 270°, 해당 물체까지 광선이 정적 구조물에 막히지 않음 — 중심 1개 광선 근사)
//  node scripts/oss/asymmetry-audit.mjs → reports/oss_upgrade/data/asymmetry.json
import fs from 'node:fs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { expertAction, nextSignal } from '../../src/agents/expert.js';
import { signalHeads } from '../../src/rl/markings.js';
import { CONFIG } from '../../src/config.js';
import { wrapAngle } from '../../src/util/math.js';
const S = CONFIG.sensors, LAMP_DY = { red: 0.65, yellow: 0, green: -0.65 }, HF = (12 * Math.PI) / 180, VF = (15 * Math.PI) / 180;
const cand = JSON.parse(fs.readFileSync('public/models/ppo-l3-candidate.json', 'utf8')), pi = policyFromJSON(cand), norm = ObsNorm.fromJSON(cand.obsNorm), nb = new Float32Array(OBS_N);
function lampVisible(world, ego, sig) {
  const c = Math.cos(ego.h), sn = Math.sin(ego.h), sx = ego.x + c * (ego.hl + 0.1), sz = ego.z + sn * (ego.hl + 0.1);
  let best = { vis: false, dist: null, why: 'no_head' };
  for (const h of signalHeads(world.network)) {
    if (h.inter !== sig.inter.id) continue;
    const dx = h.x - sx, dz = h.z - sz, dist = Math.hypot(dx, dz), fwd = dx * c + dz * sn, lat = -dx * sn + dz * c, face = (-dx * h.nx + -dz * h.nz) / dist;
    if (face <= 0 || fwd <= 0) continue;   // 이 차를 향하지 않는 머리
    const el = Math.atan2(h.y + LAMP_DY[sig.state] - 1.45, dist);
    const why = dist > 120 ? 'too_far' : Math.abs(Math.atan2(lat, fwd)) > HF ? 'outside_hfov' : el > VF ? 'above_vfov(too_close)' : el < 0 ? 'below' : 'visible';
    if (why === 'visible') return { vis: true, dist, why };
    best = { vis: false, dist, why };
  }
  return best;
}
function segBlocked(world, x0, z0, x1, z1) {
  const d = Math.hypot(x1 - x0, z1 - z0), dx = (x1 - x0) / d, dz = (z1 - z0) / d;
  for (const s of world.network.staticSegmentsNear(x0, z0, d + 1)) {
    const ex = s[2] - s[0], ez = s[3] - s[1], den = dx * ez - dz * ex; if (Math.abs(den) < 1e-9) continue;
    const t = ((s[0] - x0) * ez - (s[1] - z0) * ex) / den, u = ((s[0] - x0) * dz - (s[1] - z0) * dx) / den;
    if (t > 0.05 && t < d - 0.3 && u >= 0 && u <= 1) return true;
  }
  return false;
}
function objVisible(world, ego, ref) {
  const dx = ref.x - ego.x, dz = ref.z - ego.z, dist = Math.hypot(dx, dz), bearing = wrapAngle(Math.atan2(dz, dx) - ego.h);
  // 레이더 관측: 범위 안 물체를 거리순으로 세워 상위 2개
  const cands = [];
  for (const o of world.cars) if (o !== ego && o.alive && !o.sensorHidden) { const d = Math.hypot(o.x - ego.x, o.z - ego.z), b = wrapAngle(Math.atan2(o.z - ego.z, o.x - ego.x) - ego.h); if (d <= S.radar.range && Math.abs(b) <= (S.radar.fovDeg * Math.PI) / 360) cands.push({ o, d }); }
  for (const p of world.peds) if (!p.sensorHidden) { const d = Math.hypot(p.x - ego.x, p.z - ego.z), b = wrapAngle(Math.atan2(p.z - ego.z, p.x - ego.x) - ego.h); if (d <= S.radar.range && Math.abs(b) <= (S.radar.fovDeg * Math.PI) / 360) cands.push({ o: p, d }); }
  cands.sort((a, b) => a.d - b.d);
  const radarObs = cands.slice(0, 2).some((c) => c.o === ref);
  const lidar = !ref.sensorHidden && dist <= S.lidar.maxRange && Math.abs(bearing) <= (S.lidar.fovDeg * Math.PI) / 360 && !segBlocked(world, ego.x, ego.z, ref.x, ref.z);
  return { radarObs, lidar, dist, inRadarRange: cands.some((c) => c.o === ref) };
}
const tally = {}, add = (k, v = 1) => (tally[k] = (tally[k] || 0) + v), lightWhy = {}, lightDistInvisible = [];
let steps = 0;
for (const lv of [3, 5]) for (let s = 0; s < 30; s++) {
  const env = new DrivingEnv(); let o = env.reset(1000 + s, lv), r;
  do {
    const w = env.world, ego = env.ego, ex = expertAction(w, ego); steps++;
    add(`reason:${ex.reason}`);
    if (ex.reason === 'red light') {
      const sig = nextSignal(w, ego); const v = sig ? lampVisible(w, ego, sig) : { vis: false, why: 'no_sig' };
      add(`light:${v.vis ? 'visible' : 'invisible'}`); lightWhy[v.why] = (lightWhy[v.why] || 0) + 1; if (!v.vis && v.dist !== null) lightDistInvisible.push(sig.stopDist);
    } else if (['follow', 'hazard', 'pedestrian', 'emergency'].includes(ex.reason)) {
      const ob = (ex.obstacles || []).filter((q) => (q.kind === 'car' || q.kind === 'ped' || q.kind === 'cap') && q.ref).sort((a, b) => a.gap - b.gap)[0];
      if (ob) { const v = objVisible(w, ego, ob.ref); add(`obj:${ex.reason}:${v.radarObs ? 'radarObs' : v.lidar ? 'lidarOnly' : v.inRadarRange ? 'radarRangeNotTop2' : 'invisible'}`); }
    }
    const a = pi.forward(norm.apply(o, nb)); r = env.step([a[0], a[1]]); o = r.obs;
  } while (!r.done && !r.truncated);
}
const q = (a, p) => { a = a.slice().sort((x, y) => x - y); return a.length ? +a[Math.floor(p * (a.length - 1))].toFixed(1) : null; };
const out = { def: '스크립트 머리말', drivingPolicy: 'public/models/ppo-l3-candidate.json (결정론 μ)', seeds: 'L3·L5 × 1000~1029 (학습 범위)', steps, tally, lightInvisibleWhy: lightWhy, lightInvisibleStopDist: { p10: q(lightDistInvisible, 0.1), p50: q(lightDistInvisible, 0.5), p90: q(lightDistInvisible, 0.9) } };
fs.mkdirSync('reports/oss_upgrade/data', { recursive: true }); fs.writeFileSync('reports/oss_upgrade/data/asymmetry.json', JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, null, 1));
