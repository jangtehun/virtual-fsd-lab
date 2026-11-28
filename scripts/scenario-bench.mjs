// 시나리오 벤치마크: 12개 유형 × 블라인드 시드(900000~) × 난이도 → 유형별 완주·실패 원인
//  node scripts/scenario-bench.mjs <출력.json> [--n 10] [--d 0.5] <모델...>   (모델 대신 'expert'면 전문가 기준선)
import fs from 'node:fs';
import { DrivingEnv } from '../src/rl/env.js';
import { OBS_N, ObsNorm } from '../src/rl/obs.js';
import { policyFromJSON } from '../src/rl/ppo.js';
import { TYPE_IDS, generateScenario } from '../src/scenarios/generator.js';
const args = process.argv.slice(2), out = args.shift(), opt = (k, d) => { const i = args.indexOf('--' + k); if (i < 0) return d; const v = Number(args[i + 1]); args.splice(i, 2); return v; };
const N = opt('n', 10), D = opt('d', 0.5), res = { n: N, difficulty: D, seeds: `900000..${900000 + N - 1}`, models: {} };
export function benchModel(m, n = N, d = D) {
  const pi = m === 'expert' ? null : policyFromJSON(m), norm = m === 'expert' ? null : ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N), R = {};
  for (const type of TYPE_IDS) {
    const env = new DrivingEnv(); let ok = 0; const reasons = {};
    for (let s = 0; s < n; s++) {
      let o = env.resetScenario(generateScenario(type, 900000 + s, d)), r;
      do { r = env.step(pi ? Array.from(pi.forward(norm.apply(o, nb))) : env.expertAct()); o = r.obs; } while (!r.done && !r.truncated);
      if (r.info.reason) reasons[r.info.reason] = (reasons[r.info.reason] || 0) + 1; else ok++;
    }
    R[type] = { ok, n, reasons };
  }
  return R;
}
if (out) {
  for (const f of args) {
    const R = benchModel(f === 'expert' ? 'expert' : JSON.parse(fs.readFileSync(f, 'utf8')));
    res.models[f] = R;
    const tot = Object.values(R).reduce((a, r) => a + r.ok, 0);
    console.log(`${f}: 전체 ${tot}/${TYPE_IDS.length * N} · ` + Object.entries(R).map(([k, v]) => `${k} ${v.ok}`).join(' · '));
  }
  fs.writeFileSync(out, JSON.stringify(res, null, 1));
}
