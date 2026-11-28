// P10 회귀 검증: 계측 훅을 넣은 현재 src/rl/ppo.js 와 P10 이전 커밋(2f830cf)의 ppo.js 를 나란히 불러와
//  1) 저장 모델(챔피언·L3 후보)의 추론 출력이 비트 단위로 같은지 (실제 주행 관측 + 무작위 관측)
//  2) 학습 연산(bcFit · PPO update · auxStep mse/kl · afterAux · exportActor)이 훅 없이 비트 단위로 같은지 — 저장하지 않는 임시 망·합성 데이터
//  node tests/p10-regression.mjs
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import { execSync } from 'node:child_process';
import * as NEW from '../src/rl/ppo.js';
import { DrivingEnv } from '../src/rl/env.js';
import { OBS_N, ObsNorm } from '../src/rl/obs.js';
await tf.setBackend('cpu');
const REF = '2f830cf', tmp = new URL('../src/rl/_ppo_pre_p10_tmp.mjs', import.meta.url);
fs.writeFileSync(tmp, execSync(`git show ${REF}:src/rl/ppo.js`));
let OLD; try { OLD = await import(tmp.href); } finally { fs.rmSync(tmp, { force: true }); }
let fail = 0; const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };
const same = (a, b) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
// 1) 추론
for (const f of ['public/models/ppo-champion.json', 'public/models/ppo-l3-candidate.json']) {
  const J = JSON.parse(fs.readFileSync(f, 'utf8')), a = NEW.policyFromJSON(J), b = OLD.policyFromJSON(J), nm = ObsNorm.fromJSON(J.obsNorm), x = new Float32Array(OBS_N);
  const env = new DrivingEnv(); let o = env.reset(900003, 3), n = 0, eq = true;
  for (let k = 0; k < 1500; k++) { const z = nm.apply(o, x), ya = Array.from(a.forward(z)), yb = Array.from(b.forward(z)); eq &&= same(ya, yb); n++; const r = env.step(ya); o = r.obs; if (r.done || r.truncated) o = env.reset(900004 + k, 5); }
  let t = 11; const R = () => { t = (Math.imul(t, 1103515245) + 12345) >>> 0; return t / 4294967296; };
  for (let k = 0; k < 2000; k++) { const z = Float32Array.from({ length: OBS_N }, () => (R() * 2 - 1) * 4); eq &&= same(Array.from(a.forward(z)), Array.from(b.forward(z))); n++; }
  ok(eq, `${f}: 추론 출력 ${n}개 관측에서 P10 이전 코드와 비트 단위 동일`);
}
// 2) 학습 연산
let t = 99; const R = () => { t = (Math.imul(t, 1103515245) + 12345) >>> 0; return t / 4294967296; };
const N = 512, buf = { obs: new Float32Array(N * OBS_N).map(() => R() * 2 - 1), act: new Float32Array(N * 2).map(() => R() - 0.5), muRef: new Float32Array(N * 2).map(() => R() * 0.2), logp: new Float32Array(N).map(() => -1 - R()), adv: new Float32Array(N).map(() => R() - 0.5), ret: new Float32Array(N).map(R), n: N };
const X = buf.obs.subarray(0, 256 * OBS_N), M = buf.act.subarray(0, 512), cand = JSON.parse(fs.readFileSync('public/models/ppo-l3-candidate.json', 'utf8'));
function run(L, tag) {
  const ac = new L.ActorCritic(OBS_N, 2, { seed: 5, logStd0: -1.6 }); ac.loadActor(cand);
  const h = ac.bcFit(buf.obs, buf.act, { epochs: 1, batch: 128 });
  const st = ac.update(buf, { epochs: 3, klBeta: 0.1, logStdRef: -1.6 });
  const l = []; for (let k = 0; k < 3; k++) { l.push(ac.auxStep(X, M, { mode: 'mse', ...(tag ? { tag: 'self' } : {}) }), ac.auxStep(X, M, { mode: 'kl', logStdT: [-1.6, -1.6], ...(tag ? { tag: 'distill' } : {}) })); }
  ac.afterAux(); const ex = JSON.stringify(ac.exportActor()), cw = ac.critic.getWeights().flatMap((w) => Array.from(w.dataSync()));
  ac.dispose(); return { h, st, l, ex, cw };
}
const o = run(OLD, false), n = run(NEW, true);
ok(same(o.h, n.h), `bcFit 손실 곡선 동일 (${o.h.length}개)`);
ok(['pg', 'vf', 'kl', 'approxKL', 'nb', 'stopped'].every((k) => Object.is(o.st[k], n.st[k])), 'PPO update 통계 동일 (pg·vf·kl·approxKL·nb·stopped)');
ok(same(o.l, n.l), 'auxStep(mse·kl, tag 옵션 포함) 손실 동일');
ok(o.ex === n.ex, '학습 후 exportActor JSON 문자열 동일 (Actor 가중치·logσ)');
ok(same(o.cw, n.cw), 'Critic 가중치 동일');
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과'); process.exit(fail ? 1 : 0);
