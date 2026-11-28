// P8 병목 측정 (Node): 결정 1회(물리 2스텝 + 센서 + 관측 + 추론)를 구성 요소별로 계측, PPO 업데이트 시간·텐서 누수·메모리
//  node scripts/profile.mjs [--level 3] [--steps 3000] [--model public/models/ppo-l3-candidate.json]
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import { DrivingEnv, ACT_N } from '../src/rl/env.js';
import { OBS_N, ObsNorm } from '../src/rl/obs.js';
import { ActorCritic, policyFromJSON } from '../src/rl/ppo.js';
await tf.setBackend('cpu');
const sArg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const LV = Number(sArg('level', 3)), STEPS = Number(sArg('steps', 3000)), MF = sArg('model', 'public/models/ppo-l3-candidate.json'), OUT = sArg('out', null);
const m = JSON.parse(fs.readFileSync(MF, 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N);
const T = {}, now = () => performance.now(), wrap = (obj, k, name) => { const f = obj[k].bind(obj); obj[k] = (...a) => { const t = now(); const r = f(...a); T[name] = (T[name] || 0) + now() - t; return r; }; };
const env = new DrivingEnv(); let o = env.reset(900000, LV), n = 0, seed = 900000;
const instrument = () => { wrap(env.world, 'step', 'physics'); wrap(env.sensors, 'lidar', 'lidar'); wrap(env.sensors, 'radar', 'radar'); wrap(env.obsB, 'frame', 'frame(전체)'); if (env.nav) wrap(env.nav, 'plan', 'nav'); if (env.sensors.gnssImu) wrap(env.sensors, 'gnssImu', 'gnss'); };
instrument();
const t0 = now();
for (let i = 0; i < STEPS; i++) {
  let t = now(); const x = norm.apply(o, nb); T.norm = (T.norm || 0) + now() - t;
  t = now(); const a = pi.forward(x); T.policy = (T.policy || 0) + now() - t;
  t = now(); const r = env.step([a[0], a[1]]); T['env.step(전체)'] = (T['env.step(전체)'] || 0) + now() - t;
  o = r.obs; n++;
  if (r.done || r.truncated) { o = env.reset(++seed, LV); instrument(); }
}
const total = now() - t0, per = (k) => ((T[k] || 0) / n) * 1000;
const rows = Object.keys(T).map((k) => [k, per(k)]).sort((a, b) => b[1] - a[1]);
T['refl+light+기타(frame − lidar)'] = (T['frame(전체)'] || 0) - (T.lidar || 0);
console.log(`L${LV} 결정 ${n}회 · ${(n / (total / 1000)).toFixed(0)} 결정/초 (실시간 ${((n / 15) / (total / 1000)).toFixed(0)}배)`);
for (const [k, v] of [...rows, ['refl+light+기타(frame − lidar)', per('refl+light+기타(frame − lidar)')]]) console.log(`  ${k.padEnd(32)} ${v.toFixed(1)} µs/결정`);
// PPO 업데이트 시간·텐서 누수
const ac = new ActorCritic(OBS_N, ACT_N, { seed: 1 }), N = 2048, buf = { obs: new Float32Array(N * OBS_N).map(Math.random), act: new Float32Array(N * ACT_N), muRef: new Float32Array(N * ACT_N), logp: new Float32Array(N).fill(-1), adv: new Float32Array(N).map(() => Math.random() - 0.5), ret: new Float32Array(N).map(Math.random), n: N };
ac.update(buf, { epochs: 1 }); const tens0 = tf.memory().numTensors, tu = now(); ac.update(buf, { epochs: 6, klBeta: 0.1 }); const tUpd = now() - tu;
const ta = now(); for (let k = 0; k < 24; k++) ac.auxStep(buf.obs.subarray(0, 256 * OBS_N), buf.act.subarray(0, 256 * ACT_N), { mode: 'kl', logStdT: [-1.6, -1.6] }); const tAux = now() - ta;
console.log(`PPO 업데이트 2048표본×6epoch ${(tUpd / 1000).toFixed(2)}초 · 보존 손실 24스텝 ${(tAux / 1000).toFixed(2)}초 · 텐서 증감 ${tf.memory().numTensors - tens0} · 힙 ${(process.memoryUsage().heapUsed / 1e6).toFixed(0)}MB`);
if (OUT) fs.writeFileSync(OUT, JSON.stringify({ level: LV, decisions: n, decisionsPerSec: n / (total / 1000), usPerDecision: Object.fromEntries(Object.keys(T).map((k) => [k, per(k)])), ppoUpdateSec: tUpd / 1000, auxSec: tAux / 1000, heapMB: process.memoryUsage().heapUsed / 1e6 }, null, 1));
