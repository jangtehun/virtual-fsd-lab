// 외부 궤적 → 시나리오 명세 저장 → (선택) 모델로 주행 평가
//  node scripts/import-scenario.mjs <trajectories.json> <출력-spec.json> [--rot 30 --tx 120 --tz -40 --scale 1] [--ego 이름] [--city 시드] [--model 모델.json]
import fs from 'node:fs';
import { RoadNetwork } from '../src/world/roadNetwork.js';
import { cityVariant } from '../src/ai/scenarios.js';
import { importTrajectories } from '../src/scenarios/importTrajectories.js';
import { DrivingEnv } from '../src/rl/env.js';
import { OBS_N, ObsNorm } from '../src/rl/obs.js';
import { policyFromJSON } from '../src/rl/ppo.js';
const a = process.argv.slice(2), [inp, outp] = a, opt = (k, d) => { const i = a.indexOf('--' + k); return i > 0 ? a[i + 1] : d; };
const city = opt('city', null), net = city !== null ? cityVariant(Number(city)) : new RoadNetwork();
const res = importTrajectories(JSON.parse(fs.readFileSync(inp, 'utf8')), net, { align: { rotationDeg: Number(opt('rot', 0)), tx: Number(opt('tx', 0)), tz: Number(opt('tz', 0)), scale: Number(opt('scale', 1)) }, ego: opt('ego', null), map: { citySeed: city !== null ? Number(city) : null } });
res.warnings.forEach((w) => console.log('경고:', w));
if (res.errors.length) { res.errors.forEach((e) => console.error('오류:', e)); process.exit(2); }
fs.writeFileSync(outp, JSON.stringify(res.spec)); console.log(`저장: ${outp} · 재생 배우 ${res.spec.replay.length} · ${res.spec.duration}초`);
const mf = opt('model', null);
if (mf) {
  const m = JSON.parse(fs.readFileSync(mf, 'utf8')), pi = policyFromJSON(m), norm = ObsNorm.fromJSON(m.obsNorm), nb = new Float32Array(OBS_N), env = new DrivingEnv();
  let o = env.resetScenario(JSON.parse(fs.readFileSync(outp, 'utf8'))), r;
  do { r = env.step(Array.from(pi.forward(norm.apply(o, nb)))); o = r.obs; } while (!r.done && !r.truncated);
  console.log(`평가 ${mf}: ${r.info.reason ? '실패 ' + r.info.reason : '완주'} · ${env.stats.dist.toFixed(0)}m · ${env.t.toFixed(1)}초`);
}
