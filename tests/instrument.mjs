// P10 계측 모듈 검증: node tests/instrument.mjs
//  저장하지 않는 무작위 초기화 망 + 합성 데이터로만 실행(실제 모델 학습 아님). 확인 항목:
//  1) 훅을 켜도 학습 계산이 비트 단위로 같다 (PPO·Critic·BC·보조 손실 모든 경로)
//  2) PathMeter 경로별 집계: 기여 비율 합 = 1, 순 변위 합 = 전체 변위
//  3) Recorder: P10 밖 경로 거부, 체크포인트 덮어쓰기 거부, 시드 독립성 검사
//  4) 텐서 누수 없음
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import { ActorCritic } from '../src/rl/ppo.js';
import { OBS_N } from '../src/rl/obs.js';
import { PathMeter, Recorder, actorFlat, checkSeedIndependence, buildProbe } from '../scripts/lib/instrument.mjs';
import { DrivingEnv } from '../src/rl/env.js';
import { ObsNorm } from '../src/rl/obs.js';
import { policyFromJSON } from '../src/rl/ppo.js';
import { evalSuite } from '../scripts/lib/evalSuite.mjs';
await tf.setBackend('cpu');
let fail = 0; const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };
let t = 99; const R = () => { t = (Math.imul(t, 1103515245) + 12345) >>> 0; return t / 4294967296; };
const N = 512, buf = { obs: new Float32Array(N * OBS_N).map(() => R() * 2 - 1), act: new Float32Array(N * 2).map(() => R() - 0.5), muRef: new Float32Array(N * 2).map(() => R() * 0.2), logp: new Float32Array(N).map(() => -1 - R()), adv: new Float32Array(N).map(() => R() - 0.5), ret: new Float32Array(N).map(R), n: N };
const X = buf.obs.subarray(0, 256 * OBS_N), M = buf.act.subarray(0, 512);
function run(withHooks) {
  const ac = new ActorCritic(OBS_N, 2, { seed: 5, logStd0: -1.6 }); let meter = null;
  if (withHooks) { const probe = { data: buf.obs.subarray(0, 64 * OBS_N), n: 64 }; meter = new PathMeter(ac, probe, actorFlat(ac)); ac.hooks = meter.hooks; }
  ac.bcFit(buf.obs, buf.act, { epochs: 1, batch: 128 });
  const st = ac.update(buf, { epochs: 2, klBeta: 0.1, logStdRef: -1.6 });
  for (let k = 0; k < 3; k++) { ac.auxStep(X, M, { mode: 'mse', tag: 'self' }); ac.auxStep(X, M, { mode: 'kl', logStdT: [-1.6, -1.6], tag: 'distill' }); }
  ac.afterAux();
  const w = actorFlat(ac), c = Float64Array.from(ac.critic.getWeights().flatMap((v) => Array.from(v.dataSync())));
  const rep = meter ? meter.report() : null; ac.dispose(); return { w, c, st, rep };
}
const a = run(false), b = run(true);
ok(a.w.length === b.w.length && a.w.every((v, i) => v === b.w[i]), 'Actor 가중치·logσ: 훅 켬/끔 비트 단위 동일');
ok(a.c.every((v, i) => v === b.c[i]), 'Critic 가중치: 훅 켬/끔 비트 단위 동일');
ok(['pg', 'vf', 'kl', 'approxKL'].every((k) => a.st[k] === b.st[k]), 'PPO 통계(pg·vf·kl·approxKL) 동일');
ok(typeof b.st.gradNormActor === 'number' && typeof b.st.gradNormCritic === 'number', `update 반환에 기울기 노름 추가 (actor ${b.st.gradNormActor.toFixed(3)} · critic ${b.st.gradNormCritic.toFixed(3)})`);
const P = b.rep.paths, names = Object.keys(P).sort();
ok(['aux:distill', 'aux:self', 'bc', 'critic', 'logstd_clamp', 'ppo_actor'].every((n) => names.includes(n)), `경로 6종 집계: ${names.join(', ')}`);
const share = Object.values(P).reduce((s, p) => s + p.shareOfTotal, 0);
ok(Math.abs(share - 1) < 1e-9, `경로별 기여 비율 합 = ${share.toFixed(12)}`);
ok(P.critic.netMoveRel === 0 && P.critic.probeActionChangeSum === 0, 'Critic 경로는 Actor 출력을 바꾸지 않음(순 변위 0)');
ok(P['aux:self'].steps === 3 && P['aux:distill'].steps === 3 && P.ppo_actor.steps > 0 && P.bc.steps === 4, `단계 수 (bc ${P.bc.steps} · ppo_actor ${P.ppo_actor.steps} · self 3 · distill 3)`);
console.log('   경로별:', JSON.stringify(Object.fromEntries(names.map((n) => [n, { share: +P[n].shareOfTotal.toFixed(3), netMoveRel: +P[n].netMoveRel.toFixed(4), gradNorm: P[n].meanGradNorm === null ? null : +P[n].meanGradNorm.toFixed(3) }]))));
// Recorder 보호 장치
{ let threw = false; try { new Recorder('public/models/x'); } catch { threw = true; } ok(threw, 'Recorder: experiments/oss/P10 밖 경로 거부');
  const dir = 'experiments/oss/P10/_unit-test'; fs.rmSync(dir, { recursive: true, force: true });
  const rec = new Recorder(dir, { purpose: 'unit test' }); rec.checkpoint(0, { dummy: true }); let ow = false; try { rec.checkpoint(0, { dummy: 2 }); } catch { ow = true; }
  ok(ow, '체크포인트 덮어쓰기 거부');
  const man = JSON.parse(fs.readFileSync(dir + '/manifest.json', 'utf8')); ok(man.metrics.perUpdate === 'not_measured' && man.metrics.periodicEval === 'not_measured', '측정 전 지표는 not_measured로 기록');
  fs.rmSync(dir, { recursive: true, force: true }); }
{ const r1 = checkSeedIndependence([1, 2, 799999]), r2 = checkSeedIndependence([500003, 850001, 900010, 900100]);
  ok(r1.ok && !r2.ok && r2.overlap_val === 1 && r2.overlap_monitor === 1 && r2.overlap_eval === 1 && r2.outOfTrainRange === 3, '시드 독립성 검사: 검증·모니터·평가 범위 겹침 검출'); }
// 계측용 추론(탐침 수집·모니터 평가)이 이후 학습 환경 주행을 바꾸지 않는지 (전역 상태 오염 없음)
{ const J = JSON.parse(fs.readFileSync('public/models/ppo-l3-candidate.json', 'utf8')), pi = policyFromJSON(J), nm = ObsNorm.fromJSON(J.obsNorm);
  const roll = () => { const env = new DrivingEnv(), x = new Float32Array(OBS_N), tr = []; let o = env.reset(123457, 3), r; for (let k = 0; k < 300; k++) { const a = pi.forward(nm.apply(o, x)); r = env.step([a[0], a[1]]); tr.push(r.reward, env.ego.x, env.ego.z, env.ego.v); o = r.obs; if (r.done || r.truncated) o = env.reset(123458, 3); } return tr; };
  const t1 = roll(); const pr = buildProbe(pi, nm, { seeds: 1, max: 64 }); evalSuite(pi, nm, [3], 2, 850000); const t2 = roll();
  ok(pr.n > 0 && t1.length === t2.length && t1.every((v, i) => Object.is(v, t2[i])), `탐침 수집(${pr.n})·모니터 평가 후에도 학습 환경 주행 궤적 비트 단위 동일`); }
// 텐서 누수
{ const ac = new ActorCritic(OBS_N, 2, { seed: 6 }); const m = new PathMeter(ac, { data: buf.obs.subarray(0, 32 * OBS_N), n: 32 }, actorFlat(ac)); ac.hooks = m.hooks;
  ac.auxStep(X, M, { tag: 'x' }); ac.update(buf, { epochs: 1 }); const n0 = tf.memory().numTensors;
  for (let k = 0; k < 5; k++) ac.auxStep(X, M, { tag: 'x' }); ac.update(buf, { epochs: 1, klBeta: 0.1 }); m.report();
  ok(tf.memory().numTensors === n0, `훅 사용 중 텐서 누수 없음 (${n0} → ${tf.memory().numTensors})`); ac.dispose(); }
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과'); process.exit(fail ? 1 : 0);
