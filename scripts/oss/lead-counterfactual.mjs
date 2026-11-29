// LEAD 정보 정렬 반사실 측정 (학습 없음 · 저장 모델 결정론 주행 · 전문가 레이블만 비교)
//  '전문가가 학생에게 안 보이는 정보를 쓴다'와 '그 정보가 실제 행동 레이블을 바꾼다'를 구분한다.
//  L3 후보가 학습 시드 범위 도로(L3·L5 × 1000~1029)를 주행하는 매 결정에서, 기존 전문가 레이블과 정보를 하나씩 제한한 전문가 레이블을 비교:
//   VIS      : 학생 관측에 들어가는 물체만 남김(레이더 상위 2개 ∪ LiDAR 시선 40m·270°)
//   VIS_ALLR : 레이더 상위 2개 제한을 없앤 경우(레이더 범위·시야 안 전부 ∪ LiDAR 시선) — VIS와의 차이 = 상위 2개 제한의 효과
//   CURVE15  : 지도 곡률 선행 거리 60m → 15m(학생 반사율 원거리 행 15m)
//   LIGHTMEM : 학생 조도 센서에 해당 램프가 안 보이면 마지막으로 보인 상태를 쓴다(이 교차로에서 본 적 없으면 신호 정보 없음 → 정지선 장애물 없음)
//   PED0     : 보행자 2초 예측 → 현재 위치만(학생 레이더는 접근 속도만 측정)
//  측정: 레이블 차이 |Δ조향|, |Δ종방향|(정규화 단위, 종방향 1 = 7 m/s²) · 차이 > 0.05 비율 · 제동↔가속 부호가 바뀐 비율
//   '정보 사용' 결정(해당 정보가 실제로 제거·변경된 결정) 기준과 전체 결정 기준을 따로 보고
//  node scripts/oss/lead-counterfactual.mjs → reports/oss_upgrade/data/lead-counterfactual.json
import fs from 'node:fs';
import { DrivingEnv, pedalsToAccelNorm } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
import { expertAction, nextSignal } from '../../src/agents/expert.js';
import { signalHeads } from '../../src/rl/markings.js';
import { CONFIG } from '../../src/config.js';
import { wrapAngle } from '../../src/util/math.js';
const S = CONFIG.sensors, LAMP_DY = { red: 0.65, yellow: 0, green: -0.65 }, HF = (12 * Math.PI) / 180, VF = (15 * Math.PI) / 180, RH = (S.radar.fovDeg * Math.PI) / 360, LH = (S.lidar.fovDeg * Math.PI) / 360;
const cand = JSON.parse(fs.readFileSync('public/models/ppo-l3-candidate.json', 'utf8')), pi = policyFromJSON(cand), norm = ObsNorm.fromJSON(cand.obsNorm), nb = new Float32Array(OBS_N);
const lab = (ex, v) => [ex.steer, pedalsToAccelNorm(ex.throttle, ex.brake, v)];
function segBlocked(world, x0, z0, x1, z1) {
  const d = Math.hypot(x1 - x0, z1 - z0); if (d < 0.5) return false; const dx = (x1 - x0) / d, dz = (z1 - z0) / d;
  for (const s of world.network.staticSegmentsNear(x0, z0, d + 1)) { const ex = s[2] - s[0], ez = s[3] - s[1], den = dx * ez - dz * ex; if (Math.abs(den) < 1e-9) continue; const t = ((s[0] - x0) * ez - (s[1] - z0) * ex) / den, u = ((s[0] - x0) * dz - (s[1] - z0) * dx) / den; if (t > 0.05 && t < d - 0.3 && u >= 0 && u <= 1) return true; }
  return false;
}
function visibility(world, ego) {
  const all = [...world.cars.filter((o) => o !== ego && o.alive), ...world.peds], inR = [];
  const lidar = new Set(), radarAll = new Set();
  for (const o of all) {
    if (o.sensorHidden) continue;
    const dx = o.x - ego.x, dz = o.z - ego.z, d = Math.hypot(dx, dz), b = wrapAngle(Math.atan2(dz, dx) - ego.h);
    if (d <= S.radar.range && Math.abs(b) <= RH) { inR.push({ o, d }); radarAll.add(o); }
    if (d <= S.lidar.maxRange && Math.abs(b) <= LH && !segBlocked(world, ego.x, ego.z, o.x, o.z)) lidar.add(o);
  }
  inR.sort((a, b) => a.d - b.d); const top2 = new Set(inR.slice(0, 2).map((x) => x.o));
  return { vis: (o) => top2.has(o) || lidar.has(o), visAllR: (o) => radarAll.has(o) || lidar.has(o) };
}
function lampVisible(world, ego, sig) {
  const c = Math.cos(ego.h), sn = Math.sin(ego.h), sx = ego.x + c * (ego.hl + 0.1), sz = ego.z + sn * (ego.hl + 0.1);
  for (const h of signalHeads(world.network)) {
    if (h.inter !== sig.inter.id) continue;
    const dx = h.x - sx, dz = h.z - sz, dist = Math.hypot(dx, dz), fwd = dx * c + dz * sn, lat = -dx * sn + dz * c, face = (-dx * h.nx + -dz * h.nz) / dist;
    if (face <= 0 || fwd <= 0 || dist > 120 || dist < 1) continue;
    const el = Math.atan2(h.y + LAMP_DY[sig.state] - 1.45, dist);
    if (Math.abs(Math.atan2(lat, fwd)) <= HF && el >= 0 && el <= VF) return true;
  }
  return false;
}
const CF = ['VIS', 'VIS_ALLR', 'CURVE15', 'LIGHTMEM', 'PED0'];
const acc = Object.fromEntries(CF.map((k) => [k, { n: 0, used: 0, dA: 0, dS: 0, gt05: 0, gt05used: 0, signFlip: 0, byReason: {} }]));
let steps = 0;
for (const lv of [3, 5]) for (let s = 0; s < 30; s++) {
  const env = new DrivingEnv(); let o = env.reset(1000 + s, lv), r; const lastSeen = new Map();
  do {
    const w = env.world, ego = env.ego, v = ego.v, base = expertAction(w, ego), L0 = lab(base, v); steps++;
    const V = visibility(w, ego), sig = nextSignal(w, ego);
    let lampVis = true; if (sig && sig.stopDist > -0.5 && sig.stopDist < 70) { lampVis = lampVisible(w, ego, sig); if (lampVis) lastSeen.set(sig.inter.id, sig.state); }
    const removed = (f) => [...w.cars.filter((q) => q !== ego && q.alive), ...w.peds].some((q) => { const dx = q.x - ego.x, dz = q.z - ego.z; return dx * dx + dz * dz < 70 * 70 && !f(q); });
    const variants = {
      VIS: { opts: { objectFilter: V.vis }, used: removed(V.vis) },
      VIS_ALLR: { opts: { objectFilter: V.visAllR }, used: removed(V.visAllR) },
      CURVE15: { opts: { curveLookahead: 15 }, used: true },
      LIGHTMEM: { opts: { lightDecision: (sg) => { if (lampVis || sg.inter.id !== (sig && sig.inter.id)) return null; const m = lastSeen.get(sg.inter.id); if (!m) return 'go'; return m === 'red' ? 'stop' : m === 'yellow' ? (sg.stopDist > (v * v) / 7 ? 'stop' : 'go') : 'go'; } }, used: !lampVis },
      PED0: { opts: { pedPredictSec: 0 }, used: w.peds.some((p) => Math.hypot(p.x - ego.x, p.z - ego.z) < 50) },
    };
    for (const k of CF) {
      const ex = expertAction(w, ego, variants[k].opts), L1 = lab(ex, v), A = acc[k], dA = Math.abs(L1[1] - L0[1]), dS = Math.abs(L1[0] - L0[0]);
      A.n++; if (variants[k].used) A.used++; A.dA += dA; A.dS += dS;
      if (dA > 0.05 || dS > 0.05) { A.gt05++; if (variants[k].used) A.gt05used++; A.byReason[base.reason] = (A.byReason[base.reason] || 0) + 1; }
      if ((L0[1] < -0.05 && L1[1] > 0.05) || (L0[1] > 0.05 && L1[1] < -0.05)) A.signFlip++;
    }
    const a = pi.forward(norm.apply(o, nb)); r = env.step([a[0], a[1]]); o = r.obs;
  } while (!r.done && !r.truncated);
}
const out = { def: '스크립트 머리말', steps, policy: 'L3 후보 결정론 주행', seeds: 'L3·L5 × 1000~1029 (학습 범위)', variants: {} };
for (const k of CF) { const A = acc[k]; out.variants[k] = { infoUsedSteps: A.used, infoUsedFrac: +(A.used / A.n).toFixed(4), labelChanged_gt005: A.gt05, labelChangedFrac: +(A.gt05 / A.n).toFixed(4), labelChangedWhenUsedFrac: A.used ? +(A.gt05used / A.used).toFixed(4) : null, brakeAccelSignFlip: A.signFlip, meanAbsDeltaAccel: +(A.dA / A.n).toFixed(5), meanAbsDeltaSteer: +(A.dS / A.n).toFixed(5), changedByBaseReason: A.byReason }; }
fs.mkdirSync('reports/oss_upgrade/data', { recursive: true }); fs.writeFileSync('reports/oss_upgrade/data/lead-counterfactual.json', JSON.stringify(out, null, 1));
console.log(JSON.stringify(out, null, 1));
