// DART 차선 복귀 수집 검증 (Node 헤드리스: 전문가 + dartStep, lab.js 수집 루프와 같은 순서)
//  1) 외란으로 실제 0.35~0.65m 근처까지 밀려나는가 (최대 이탈 분포)
//  2) 밀어내기 구간은 기록되지 않는가, 복귀 구간은 가중치 2.5로 기록되는가
//  3) 복귀 샘플 비율이 20~25%인가
//  4) 외란·복귀 중 충돌/도로 이탈/중앙선 침범이 없는가
//  5) 복귀 구간이 1.5~2.0초 규칙대로 끝나는가 (종료 시 횡오차)
//  6) world.dart가 스냅샷/복원에 포함되는가
import { rng } from '../src/util/math.js';
import { World } from '../src/world/world.js';
import { CONFIG } from '../src/config.js';
import { expertAction, planLaneChange } from '../src/agents/expert.js';
import { Navigator } from '../src/agents/navigator.js';
import { dartStep, laneError, idleKeepProb } from '../src/agents/dartRecovery.js';

let fail = 0;
const check = (name, ok, info = '') => { console.log(`  [${ok ? '통과' : '실패'}] ${name} ${info}`); if (!ok) fail++; };
const SIM_SEC = Number(process.argv[2] || 1500);
rng.setState(11);
const w = new World(11), nav = new Navigator();
nav.newTrip(w, w.ego);
const dt = CONFIG.sim.dt, recEvery = Math.round(1 / dt / CONFIG.data.recordHz);
const stats = { total: 0, dart: 0 };
let pushes = 0, pushRecorded = 0, recW = [], maxDev = [], curMax = 0, prevPhase = 'idle', recoverEnds = [], recT0 = 0;
const evDuring = { collision: 0, offroad: 0, centerline: 0 }, evAll = { collision: 0, offroad: 0, centerline: 0 };
for (let i = 0; i < SIM_SEC / dt; i++) {
  planLaneChange(w, w.ego, CONFIG.npc.laneChangeProb * 0.6);
  const a = expertAction(w, w.ego);
  const dr = dartStep(w, w.ego, a, dt, stats);
  const ph = w.dart.phase;
  if (ph === 'push' && prevPhase !== 'push') { pushes++; curMax = 0; }
  if (ph === 'push' || ph === 'recover') curMax = Math.max(curMax, Math.abs(laneError(w.ego)));
  if (prevPhase === 'push' && ph !== 'push') recT0 = w.time;
  if (prevPhase === 'recover' && ph !== 'recover') { maxDev.push(curMax); recoverEnds.push([w.time - recT0, Math.abs(laneError(w.ego))]); }
  prevPhase = ph;
  // 기록 (lab.js와 같은 규칙: 정지 대기 중복 프레임 일부 제외)
  const idle = w.ego.v < 0.2 && a.throttle < 0.02 && rng.next() > idleKeepProb(stats);
  if (i % recEvery === 0 && !idle && dr.record) {
    stats.total++;
    if (dr.dart) { stats.dart++; recW.push(dr.weight); }
    if (ph === 'push') pushRecorded++;
  }
  w.ego.controls = { steer: a.steer + dr.steerAdd, throttle: a.throttle, brake: a.brake };
  w.step(dt);
  for (const e of w.events) {
    if (e.car !== w.ego) continue;
    const k = e.type === 'collision' ? 'collision' : e.type === 'offroad' ? 'offroad' : e.type === 'centerline' ? 'centerline' : null;
    if (!k) continue;
    evAll[k]++;
    if (w.dart && (w.dart.phase === 'push' || w.dart.phase === 'recover')) evDuring[k]++;
    if (k !== 'centerline') { w.spawnCar(w.ego); w.dart = null; nav.newTrip(w, w.ego); prevPhase = 'idle'; }
  }
  if (nav.update(w, w.ego)) nav.newTrip(w, w.ego);
}
const q = (arr, p) => { const s = [...arr].sort((x, y) => x - y); return s[Math.floor(p * (s.length - 1))]; };
const ratio = stats.dart / stats.total;
console.log(`    시뮬 ${SIM_SEC}초: 기록 ${stats.total}프레임, 외란 ${pushes}회, 복귀 샘플 ${stats.dart}`);
check('외란 횟수 충분', pushes >= SIM_SEC / 30, `(${pushes}회)`);
check('최대 이탈 분포 (중앙값 0.35~0.75m)', maxDev.length > 5 && q(maxDev, 0.5) >= 0.35 && q(maxDev, 0.5) <= 0.75,
  `(5% ${q(maxDev, 0.05).toFixed(2)} / 중앙 ${q(maxDev, 0.5).toFixed(2)} / 95% ${q(maxDev, 0.95).toFixed(2)} m)`);
check('밀어내기 구간 기록 0', pushRecorded === 0, `(${pushRecorded})`);
check('복귀 샘플 가중치 = 2.5', recW.length > 0 && recW.every((x) => x === CONFIG.data.dartWeight));
check('복귀 샘플 비율 20~25%', ratio >= CONFIG.data.dartRatio[0] && ratio <= CONFIG.data.dartRatio[1], `(${(ratio * 100).toFixed(1)}%)`);
const durs = recoverEnds.map((r) => r[0]), endErr = recoverEnds.map((r) => r[1]);
check('복귀 구간 1.5~2.0초', durs.every((d) => d >= 1.5 - 1e-6 && d <= 2.0 + dt + 1e-6), `(최소 ${Math.min(...durs).toFixed(2)} / 최대 ${Math.max(...durs).toFixed(2)}초, 종료 시 횡오차 중앙 ${(q(endErr, 0.5) * 100).toFixed(0)}cm)`);
check('외란·복귀 중 충돌/도로 이탈/중앙선 침범 0', evDuring.collision + evDuring.offroad + evDuring.centerline === 0, `(외란·복귀 중 ${JSON.stringify(evDuring)}, 전체 ${JSON.stringify(evAll)})`);
// 스냅샷/복원에 DART 상태 포함
{
  w.dart = { phase: 'push', t: 0.3, steer: 0.25, dur: 0.8, target: 0.5, cool: 0, sign: 1 };
  const snap = w.snapshot();
  w.dart = null;
  w.restore(snap);
  check('World.snapshot/restore에 DART 상태 포함', w.dart && w.dart.phase === 'push' && w.dart.steer === 0.25 && snap.dart !== w.dart);
}
console.log(fail ? `실패 ${fail}건` : 'DART 복귀 수집 검증 통과');
process.exit(fail ? 1 : 0);
