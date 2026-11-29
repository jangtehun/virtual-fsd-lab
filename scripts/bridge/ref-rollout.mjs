// 연결 검증용 기준 주행 (같은 프로세스 안에서 JS만으로): 행동 열 재생 또는 기존 JS 정책 주행
//  node scripts/bridge/ref-rollout.mjs actions <level> <seed> <actions.json>  → 단계별 정규화 관측 sha1·보상·종료
//  node scripts/bridge/ref-rollout.mjs policy  <level> <seed> <model.json> [maxSteps] → 단계별 행동·관측 sha1·종료 원인 (evalLevel과 같은 결정론 μ 주행)
import fs from 'node:fs';
import crypto from 'node:crypto';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
const [mode, lv, seed, file, maxS] = process.argv.slice(2);
const cand = JSON.parse(fs.readFileSync('public/models/ppo-l3-candidate.json', 'utf8')), norm = ObsNorm.fromJSON(cand.obsNorm);
const h = (f) => crypto.createHash('sha1').update(Buffer.from(f.buffer, f.byteOffset, f.byteLength)).digest('hex');
const env = new DrivingEnv(); let o = env.reset(Number(seed), Number(lv)), r; const steps = [];
const x0 = norm.apply(o, new Float32Array(OBS_N)); const start = h(x0);
if (mode === 'actions') {
  for (const a of JSON.parse(fs.readFileSync(file, 'utf8'))) { r = env.step(a); const x = norm.apply(r.obs, new Float32Array(OBS_N)); steps.push({ h: h(x), reward: r.reward, term: !!r.done, trunc: !!r.truncated, reason: r.info.reason || null }); if (r.done || r.truncated) break; }
} else {
  const J = JSON.parse(fs.readFileSync(file, 'utf8')), pi = policyFromJSON(J), nm = ObsNorm.fromJSON(J.obsNorm), nb = new Float32Array(OBS_N), M = Number(maxS || 1e9);
  do { const a = Array.from(pi.forward(nm.apply(o, nb))); r = env.step(a); o = r.obs; steps.push({ a, h: h(norm.apply(r.obs, new Float32Array(OBS_N))), reward: r.reward }); } while (!r.done && !r.truncated && steps.length < M);
  steps.push({ end: r.info.reason || (r.truncated ? 'truncated' : null), t: env.t });
}
process.stdout.write(JSON.stringify({ start, steps }));
