// 기존 JS 학습 연산 기준값 내보내기 (저장하지 않는 무작위 망·합성 데이터, 단위 테스트용)
//  bcFit 1스텝 → auxStep(mse) → auxStep(kl, 같은 optAux 공유) → PPO update 1미니배치(klBeta 0.1) 각 단계 뒤 Actor 가중치·logσ
//  node scripts/oss/js-algo-dump.mjs <출력.json>
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import { ActorCritic, b64 } from '../../src/rl/ppo.js';
import { OBS_N } from '../../src/rl/obs.js';
await tf.setBackend('cpu');
let t = 4242; const R = () => { t = (Math.imul(t, 1103515245) + 12345) >>> 0; return t / 4294967296; };
const N = 256, A = 2, f32 = (n, g) => Float32Array.from({ length: n }, g);
const obs = f32(N * OBS_N, () => R() * 2 - 1), act = f32(N * A, () => R() - 0.5), mu = f32(N * A, () => (R() - 0.5) * 0.4), muRef = f32(N * A, () => (R() - 0.5) * 0.3);
const logp = f32(N, () => -1 - R()), adv = f32(N, () => R() - 0.5), ret = f32(N, R);
const ac = new ActorCritic(OBS_N, A, { seed: 5, logStd0: -1.6, lrBC: 5e-4 });
const snap = () => ({ layers: ac.actor.getWeights().map((w) => ({ shape: w.shape, d: b64(w.dataSync()) })), logStd: Array.from(ac.logStd.dataSync()) });
const out = { N, data: { obs: b64(obs), act: b64(act), mu: b64(mu), muRef: b64(muRef), logp: b64(logp), adv: b64(adv), ret: b64(ret) }, steps: [] };
out.steps.push({ name: 'init', ...snap() });
ac.bcFit(obs, act, { epochs: 1, batch: N }); out.steps.push({ name: 'bc', lr: 5e-4, clip: 1.0, ...snap() });
const l1 = ac.auxStep(obs, mu, { mode: 'mse', coef: 1 }); out.steps.push({ name: 'aux_mse', lr: 3e-4, clip: 0.5, loss: l1, ...snap() });
const l2 = ac.auxStep(obs, mu, { mode: 'kl', logStdT: [-1.6, -1.6], coef: 1 }); out.steps.push({ name: 'aux_kl', lr: 3e-4, clip: 0.5, loss: l2, ...snap() });
const st = ac.update({ obs, act, muRef, logp, adv, ret, n: N }, { epochs: 1, batch: N, klBeta: 0.1, logStdRef: -1.6, clip: 0.2 });
out.steps.push({ name: 'ppo', lr: 1e-4, clip: 0.5, klBeta: 0.1, logStdRef: -1.6, pg: st.pg, kl: st.kl, ...snap() });
fs.writeFileSync(process.argv[2], JSON.stringify(out));
console.log('ok', out.steps.map((s) => s.name).join(','));
