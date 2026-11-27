// 내보낸 PPO 챔피언 블라인드 평가: node scripts/eval-ppo.mjs [모델경로] [레벨들(1,2,3,4)] [시드수]
import fs from 'node:fs';
import { DrivingEnv } from '../src/rl/env.js';
import { OBS_N, ObsNorm } from '../src/rl/obs.js';
import { policyFromJSON } from '../src/rl/ppo.js';

const file = process.argv[2] || 'public/models/ppo-champion.json';
const levels = (process.argv[3] || '1,2,3,4').split(',').map(Number), n = Number(process.argv[4] || 50);
const m = JSON.parse(fs.readFileSync(file, 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm);
const nb = new Float32Array(OBS_N);
for (const lv of levels) {
  const env = new DrivingEnv(), R = { ok: 0, reasons: {}, dist: 0 };
  for (let s = 0; s < n; s++) {
    let o = env.reset(900000 + s, lv), r;
    do { r = env.step(Array.from(pi.forward(norm.apply(o, nb)))); o = r.obs; } while (!r.done && !r.truncated);
    if (r.info.reason) R.reasons[r.info.reason] = (R.reasons[r.info.reason] || 0) + 1; else R.ok++;
    R.dist += env.summary().dist;
  }
  console.log(`L${lv}: 완주 ${R.ok}/${n} · 평균 ${(R.dist / n).toFixed(0)}m · 실패 ${JSON.stringify(R.reasons)}`);
}
