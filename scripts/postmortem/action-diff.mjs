// 학습 없음: 각 모델이 자기 궤적을 주행할 때 같은 관측에서 L3 후보와 행동이 얼마나 다른지 (블라인드 시드 10개 × L2·L3)
import fs from 'node:fs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';
const cand = JSON.parse(fs.readFileSync('public/models/ppo-l3-candidate.json', 'utf8')), cp = policyFromJSON(cand), cn = ObsNorm.fromJSON(cand.obsNorm), out = {};
for (const sp of process.argv.slice(3)) {
  const [name, file] = sp.split('='), m = JSON.parse(fs.readFileSync(file, 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N), cb = new Float32Array(OBS_N);
  out[name] = {};
  for (const lv of [2, 3]) {
    const env = new DrivingEnv(); let ds = 0, da = 0, jit = 0, n = 0, prev = null, brakeSign = 0, brakeN = 0;
    for (let s = 0; s < 10; s++) { let o = env.reset(900000 + s, lv), r; prev = null;
      do { const a = pi.forward(norm.apply(o, nb)), b = cp.forward(cn.apply(o, cb)); ds += Math.abs(a[0] - b[0]); da += Math.abs(a[1] - b[1]); if (prev !== null) jit += Math.abs(a[0] - prev); prev = a[0]; if (b[1] < -0.3) { brakeN++; if (a[1] < b[1]) brakeSign++; } n++; r = env.step([a[0], a[1]]); o = r.obs; } while (!r.done && !r.truncated); }
    out[name][lv] = { steerDiff: ds / n, accelDiff: da / n, steerJitter: jit / n, strongerBrakeWhereCandBrakes: brakeN ? brakeSign / brakeN : null, n };
  }
  console.log(name, JSON.stringify(out[name], (k, v) => (typeof v === 'number' ? +v.toFixed(3) : v)));
}
fs.writeFileSync(process.argv[2], JSON.stringify(out, null, 1));
