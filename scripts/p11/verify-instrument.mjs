// P11 계측 드라이런 검증 — exp-preserve.mjs 학습 루프는 실행하지 않는다.
//  무작위 초기화 망(저장하지 않음) + 합성 데이터로 instrument.mjs · ppo.js 훅을 직접 호출해 검증하고,
//  저장 모델(챔피언·L3 후보)은 추론으로만 사용한다(가중치 불변 확인).
//  node scripts/p11/verify-instrument.mjs   → experiments/oss/P11/verify-instrument.json (+ dryrun/ 계측 산출물)
import * as tf from '@tensorflow/tfjs';
import fs from 'node:fs';
import crypto from 'node:crypto';
import { ActorCritic, policyFromJSON } from '../../src/rl/ppo.js';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { RNG } from '../../src/util/math.js';
import { PathMeter, Recorder, actorFlat, buildProbe, probeActionDelta, gaussKL } from '../lib/instrument.mjs';
await tf.setBackend('cpu');
const OUT = 'experiments/oss/P11/verify-instrument.json', DRY = 'experiments/oss/P11/dryrun';
const checks = []; const ok = (id, c, detail) => { checks.push({ id, pass: !!c, detail }); console.log(`${c ? 'PASS' : 'FAIL'}  [${id}] ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`); };
const same = (a, b) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
const sha = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const MODELS = ['public/models/ppo-champion.json', 'public/models/ppo-l3-candidate.json'], h0 = MODELS.map(sha);
const cand = JSON.parse(fs.readFileSync(MODELS[1], 'utf8')), norm = ObsNorm.fromJSON(cand.obsNorm);

// 합성 데이터
let t = 2024; const R = () => { t = (Math.imul(t, 1103515245) + 12345) >>> 0; return t / 4294967296; };
const synth = (N) => ({ obs: new Float32Array(N * OBS_N).map(() => R() * 2 - 1), act: new Float32Array(N * 2).map(() => R() - 0.5), muRef: new Float32Array(N * 2).map(() => R() * 0.2), logp: new Float32Array(N).map(() => -1 - R()), adv: new Float32Array(N).map(() => R() - 0.5), ret: new Float32Array(N).map(R), n: N });
const B1 = synth(256), B8 = synth(2048), X = B8.obs.subarray(0, 256 * OBS_N), M = B8.act.subarray(0, 512);
const optState = async (opt) => (opt ? (await opt.getWeights()).flatMap((w) => Array.from(w.tensor.dataSync())) : []);
const snap = async (ac) => ({ a: Array.from(actorFlat(ac)), c: ac.critic.getWeights().flatMap((w) => Array.from(w.dataSync())), oA: await optState(ac.optA), oC: await optState(ac.optC), oB: await optState(ac.optBC), oX: await optState(ac.optAux), rand: ac.rand() });

// ---- 1. 훅 OFF/ON: 추론 + 경로별 단일 스텝 비트 동일 ----
const OPS = [
  ['bc 1스텝', (ac) => ac.bcFit(B1.obs, B1.act, { epochs: 1, batch: 256 })],
  ['critic+ppo_actor 1스텝(+logσ clamp)', (ac) => ac.update(B1, { epochs: 1, batch: 256, klBeta: 0.1, logStdRef: -1.6 })],
  ['aux:self mse 1스텝', (ac) => ac.auxStep(X, M, { mode: 'mse', tag: 'self' })],
  ['aux:failure_mix mse 1스텝', (ac) => ac.auxStep(X, M, { mode: 'mse', tag: 'failure_mix' })],
  ['aux:risk mse 1스텝', (ac) => ac.auxStep(X, M, { mode: 'mse', tag: 'risk' })],
  ['aux:replay mse 1스텝', (ac) => ac.auxStep(X, M, { mode: 'mse', tag: 'replay' })],
  ['aux:distill kl 1스텝', (ac) => ac.auxStep(X, M, { mode: 'kl', logStdT: [-1.6, -1.6], tag: 'distill' })],
  ['afterAux sync', (ac) => ac.afterAux()],
];
async function trace(withHooks) {
  const ac = new ActorCritic(OBS_N, 2, { seed: 11, logStd0: -1.6 }); let meter = null;
  if (withHooks) { meter = new PathMeter(ac, { data: B8.obs.subarray(0, 64 * OBS_N), n: 64 }, actorFlat(ac), { probeEvery: 1 }); ac.hooks = meter.hooks; }
  const steps = [], xs = B8.obs.subarray(0, OBS_N);
  const infer = () => ({ js: Array.from(ac.pi.forward(xs)), tfj: tf.tidy(() => Array.from(ac.actor.apply(tf.tensor2d(B8.obs.subarray(0, 32 * OBS_N), [32, OBS_N])).dataSync())), v: ac.value(xs) });
  steps.push({ name: '초기 추론', inf: infer() });
  for (const [name, f] of OPS) { const r = f(ac); steps.push({ name, ret: r === undefined ? null : JSON.stringify(r, (k, v) => (k === 'gradNormActor' || k === 'gradNormCritic' ? undefined : v)), s: await snap(ac), inf: infer() }); }
  return { ac, meter, steps };
}
const off = await trace(false), on = await trace(true);
for (let i = 0; i < off.steps.length; i++) {
  const a = off.steps[i], b = on.steps[i];
  const eqInf = same(a.inf.js, b.inf.js) && same(a.inf.tfj, b.inf.tfj) && Object.is(a.inf.v, b.inf.v);
  const eqS = !a.s || (same(a.s.a, b.s.a) && same(a.s.c, b.s.c) && same(a.s.oA, b.s.oA) && same(a.s.oC, b.s.oC) && same(a.s.oB, b.s.oB) && same(a.s.oX, b.s.oX) && Object.is(a.s.rand, b.s.rand) && a.ret === b.ret);
  ok(`1.bit.${i}`, eqInf && eqS, `${a.name}: 추론(JSPolicy·tf·value)${a.s ? ' · Actor/Critic 가중치 · Adam 상태(optA/optC/optBC/optAux) · 반환값 · ac.rand 다음 값' : ''} 비트 동일`);
}
off.ac.dispose(); on.ac.dispose();

// ---- 2·3·4. 업데이트 1회 드라이런 (exp-preserve와 같은 기록 형식) — 기록 정합성 · 텐서 누수 · RNG ----
fs.rmSync(DRY, { recursive: true, force: true });
const trainRng = new RNG(70011), rngS0 = trainRng.s;
let mathRandCalls = 0; const MR = Math.random; Math.random = () => { mathRandCalls++; return MR(); };
const ac = new ActorCritic(OBS_N, 2, { seed: 12, logStd0: -1.6 });
const rec = new Recorder(DRY, { script: 'scripts/p11/verify-instrument.mjs', kind: 'dry-run (random net, synthetic data, single update)', updates: 1 });
const probe = buildProbe(policyFromJSON(cand), norm, { seeds: 1, max: 128 });   // 탐침은 L3 후보 추론 주행 상태
const ref = actorFlat(ac), meter = new PathMeter(ac, probe, ref, { probeEvery: 2 }); ac.hooks = meter.hooks;
const mathAfterSetup = mathRandCalls;
const snapPi = () => policyFromJSON({ ...ac.exportActor(), obsNorm: cand.obsNorm });
// 사전 단계: 단계 0 BC 흉내(합성) + 시작 전 평가·체크포인트
ac.bcFit(B8.obs, B8.act, { epochs: 1, batch: 256 }); rec.expose('stage0_bc:self', 'synthetic', 2048);
rec.periodicEval(-1, ac.pi, norm, { levels: [2], n: 2 }); rec.checkpoint(-1, { ...ac.exportActor(), diagnosticOnly: true, dryRun: true });
meter.takeWindow();
const calls = { ppo: 0, aux: {} }, CYCLE = async () => {
  const pi0 = snapPi(); rec.expose('ppo_rollout', 'synthetic', B8.n);
  const st = ac.update(B8, { epochs: 2, klBeta: 0.1, logStdRef: -1.6 }); const pi1 = snapPi();
  for (let k = 0; k < 3; k++) for (const [tag, mode] of [['failure_mix', 'mse'], ['risk', 'mse'], ['self', 'mse'], ['replay', 'mse'], ['distill', 'kl']]) {
    ac.auxStep(X, M, { mode, tag, ...(mode === 'kl' ? { logStdT: [-1.6, -1.6] } : {}) }); calls.aux[tag] = (calls.aux[tag] || 0) + 1; rec.expose(tag, 'synthetic', 256);
  }
  ac.afterAux(); const pi2 = snapPi(), cum = meter.report(), win = meter.takeWindow();
  rec.logUpdate({ u: 0, ppo: { pg: st.pg, vf: st.vf, klAnchor: st.kl, approxKL: st.approxKL, gradNormActor: st.gradNormActor, gradNormCritic: st.gradNormCritic, nb: st.nb },
    probeAction: { byPPO: probeActionDelta(pi0, pi1, probe), byAux: probeActionDelta(pi1, pi2, probe) }, paths: win, cumulative: { totalRelChange: cum.totalRelChange, klToRefOnProbe: cum.klToRefOnProbe, share: Object.fromEntries(Object.entries(cum.paths).map(([k, v]) => [k, v.shareOfTotal])) } });
  return { st, cum, win };
};
const c1 = await CYCLE();
// 누수: 최적화기 변수가 모두 생긴 뒤 두 번째 사이클 전후 비교 (두 번째 사이클은 기록하지 않고 메모리만 측정)
const nT0 = tf.memory().numTensors; const mb0 = tf.memory().numBytes;
{ const st = ac.update(B8, { epochs: 2, klBeta: 0.1, logStdRef: -1.6 }); for (const tag of ['self', 'distill']) ac.auxStep(X, M, { mode: tag === 'distill' ? 'kl' : 'mse', tag, logStdT: [-1.6, -1.6] }); ac.afterAux(); meter.report(); meter.takeWindow(); probeActionDelta(snapPi(), snapPi(), probe); void st; }
const nT1 = tf.memory().numTensors, mb1 = tf.memory().numBytes;
rec.periodicEval(0, ac.pi, norm, { levels: [2], n: 2 }); rec.checkpoint(0, { ...ac.exportActor(), diagnosticOnly: true, dryRun: true });
rec.trackSeed(123); rec.trackSeed(500005); const si = rec.seedIndependence(); rec.finish({ note: 'dry run only — not a training run' });
Math.random = MR;

// 2. 기록 정합성
const lines = fs.readFileSync(`${DRY}/updates.jsonl`, 'utf8').trim().split('\n').map((l) => JSON.parse(l)), L0 = lines[0], man = JSON.parse(fs.readFileSync(`${DRY}/manifest.json`, 'utf8'));
ok('2.jsonl', lines.length === 1 && L0.u === 0 && typeof L0.ppo.gradNormActor === 'number' && L0.probeAction.byPPO && L0.exposureCumulative, `updates.jsonl 1줄 · PPO 통계·기울기 노름·탐침 변화·누적 노출량 포함`);
const W = c1.win, expectAux = Object.fromEntries(Object.entries(calls.aux).map(([k, v]) => ['aux:' + k, v]));
ok('2.calls', Object.entries(expectAux).every(([p, n]) => W[p] && W[p].steps === n) && W.ppo_actor.steps === c1.st.nb && W.critic.steps === c1.st.nb && W.logstd_clamp.steps === 1,
  { aux: Object.fromEntries(Object.entries(expectAux).map(([p, n]) => [p, `${W[p] && W[p].steps}/${n}`])), ppo_actor: `${W.ppo_actor.steps}/${c1.st.nb}`, critic: `${W.critic.steps}`, logstd_clamp: W.logstd_clamp.steps });
const shareSum = Object.values(c1.cum.paths).reduce((a, p) => a + p.shareOfTotal, 0);
const cur = actorFlat(ac); // 두 번째 사이클 이후 상태 → 순 변위 합 = 현재 − 기준 (전 구간, 모든 경로)
let err = 0, tot = 0; for (let i = 0; i < cur.length; i++) { let s = 0; for (const P of Object.values(meter.paths)) s += P.net[i]; err = Math.max(err, Math.abs(s - (cur[i] - ref[i]))); tot = Math.max(tot, Math.abs(cur[i] - ref[i])); }
ok('2.share', Math.abs(shareSum - 1) < 1e-9, `경로별 기여 비율 합 ${shareSum.toFixed(12)} (첫 사이클 누적)`);
ok('2.net', err <= 1e-9 * Math.max(1, tot) + 1e-12, `경로별 순 변위 합 = 기준 대비 전체 변위 (최대 오차 ${err.toExponential(2)}, 최대 변위 ${tot.toExponential(2)})`);
ok('2.critic', c1.cum.paths.critic.netMoveRel === 0, 'Critic 경로의 Actor 순 변위 0');
const lrOk = c1.cum.paths.ppo_actor.lr === ac.optA.learningRate && c1.cum.paths['aux:self'].lr === ac.optAux.learningRate && c1.cum.paths.bc.lr === ac.optBC.learningRate && c1.cum.paths.critic.lr === ac.optC.learningRate;
ok('2.lr', lrOk, { bc: c1.cum.paths.bc.lr, critic: c1.cum.paths.critic.lr, ppo_actor: c1.cum.paths.ppo_actor.lr, aux: c1.cum.paths['aux:self'].lr });
ok('2.kl', Object.values(c1.cum.paths).every((p) => p.probeKLStepSum === null || p.probeKLStepSum >= -1e-9) && c1.cum.klToRefOnProbe >= 0, `탐침 KL ≥ 0 (기준 대비 ${c1.cum.klToRefOnProbe.toExponential(3)})`);
const ex = L0.exposureCumulative;
ok('2.expose', ex['ppo_rollout|synthetic'] === 2048 && ex['self|synthetic'] === 768 && ex['stage0_bc:self|synthetic'] === 2048, `노출량: ${JSON.stringify(ex)}`);
ok('2.manifest', man.status === 'finished' && man.metrics.perUpdate === 'measured' && man.metrics.periodicEval === 'measured' && man.metrics.checkpoints === 'measured' && si.overlap_val === 1, `manifest 상태·측정 표시·시드 독립성 검출(500005 → val 겹침 1)`);
let guard = 0; try { rec.checkpoint(0, {}); } catch { guard++; } try { new Recorder('public/models/x'); } catch { guard++; }
ok('2.guard', guard === 2, '체크포인트 덮어쓰기 · 진단 디렉터리 밖 쓰기 거부');
// 3. 누수
ok('3.leak', nT1 === nT0 && mb1 === mb0, `두 번째 업데이트 사이클 전후 텐서 ${nT0} → ${nT1} · 바이트 ${mb0} → ${mb1}`);
// 4. RNG
ok('4.rng.train', trainRng.s === rngS0, `학습 RNG 상태 불변 (${rngS0} → ${trainRng.s})`);
ok('4.rng.math', mathRandCalls === 0, `계측·탐침·평가·기록 중 Math.random 호출 ${mathRandCalls}회 (설정 직후 ${mathAfterSetup})`);
{ const roll = () => { const env = new DrivingEnv(), x = new Float32Array(OBS_N), pi = policyFromJSON(cand), tr = []; let o = env.reset(424242, 3); for (let k = 0; k < 400; k++) { const a = pi.forward(norm.apply(o, x)); const r = env.step([a[0], a[1]]); tr.push(r.reward, env.ego.x, env.ego.v, ...o.subarray(0, 45)); o = r.obs; if (r.done || r.truncated) o = env.reset(424243, 3); } return tr; };
  const r1 = roll(); buildProbe(policyFromJSON(cand), norm, { seeds: 2, max: 64 }); const r2 = roll();
  ok('4.rng.env', same(r1, r2), '탐침 수집 전후 학습 환경 궤적·관측(센서 잡음 포함) 동일'); }
ac.dispose();

// ---- 5. 추론 모드에서 저장 모델 가중치 불변 ----
for (const f of MODELS) {
  const J = JSON.parse(fs.readFileSync(f, 'utf8')), s0 = JSON.stringify(J), pi = policyFromJSON(J), w0 = JSON.stringify(pi.layers.map((l) => [Array.from(l.W), Array.from(l.b)]));
  const a2 = new ActorCritic(OBS_N, 2, { seed: 1 }); a2.loadActor(J); const f0 = Array.from(actorFlat(a2));
  const pr = buildProbe(pi, ObsNorm.fromJSON(J.obsNorm), { seeds: 1, max: 64 }); const m2 = new PathMeter(a2, pr, actorFlat(a2)); a2.hooks = m2.hooks;
  probeActionDelta(pi, pi, pr); m2.report(); m2.takeWindow(); gaussKL([0, 0], [-1, -1], [0, 0], [-1, -1]);
  const tmp = new Recorder(`${DRY}/infer-${f.includes('champion') ? 'champion' : 'cand'}`, { kind: 'inference-only check' }); tmp.periodicEval(-1, pi, ObsNorm.fromJSON(J.obsNorm), { levels: [2], n: 2 }); tmp.finish();
  const w1 = JSON.stringify(pi.layers.map((l) => [Array.from(l.W), Array.from(l.b)])), f1 = Array.from(actorFlat(a2));
  ok(`5.${f.includes('champion') ? 'champion' : 'cand'}`, w1 === w0 && same(f0, f1) && JSON.stringify(J) === s0, `${f}: 탐침·평가·계측 보고 후 JSPolicy·ActorCritic 가중치·JSON 불변`);
  a2.dispose();
}
ok('5.hash', MODELS.every((f, i) => sha(f) === h0[i]), '모델 파일 SHA-256 실행 전후 동일');

// ---- 6. exp-preserve 계측 코드의 정적 가드 검사 (실행하지 않음) ----
function staticGuard(src) { let depth = 0, guardDepth = [], bad = [];
  src.forEach((line, i) => {
    const opens = (line.match(/\{/g) || []).length, closes = (line.match(/\}/g) || []).length;
    const uses = /\b(INSTR|METER|PROBE)\b\./.test(line) || /\bsnapPi\(\)|probeActionDelta\(|instEval\(/.test(line);
    const inline = /if \(INSTR\)|INSTR \?|if \(INSTR_|=> \{ const row = INSTR|const instEval|const INSTR = |INST_DIR \?/.test(line) || /^\s*\/\//.test(line);
    if (uses && !inline && !guardDepth.length) bad.push(i + 1);
    if (/if \(INSTR\) \{/.test(line) && opens > closes) guardDepth.push(depth + 1);
    depth += opens - closes; while (guardDepth.length && depth < guardDepth[guardDepth.length - 1]) guardDepth.pop();
  });
  return bad; }
{ const src = fs.readFileSync('scripts/exp-preserve.mjs', 'utf8').split('\n'), bad = staticGuard(src);
  ok('6.static', bad.length === 0, bad.length ? `가드 밖 계측 사용 줄: ${bad.join(', ')}` : 'exp-preserve.mjs의 계측 사용 줄이 모두 INSTR 가드 안 (정적 검사)');
  // 음성 대조: 가드 없는 계측 호출 한 줄을 끼워 넣은 사본은 검출돼야 함
  const i = src.findIndex((l) => l.startsWith('function auxBatch')), inj = [...src.slice(0, i), 'METER.report();', ...src.slice(i)], b2 = staticGuard(inj);
  ok('6.static.neg', b2.length === 1 && b2[0] === i + 1, `음성 대조: 가드 없는 'METER.report()' 삽입 시 검출 (줄 ${b2.join(',')})`); }

const res = { ranAt: new Date().toISOString(), executed: ['훅 OFF/ON 추론·경로별 단일 스텝 비트 비교 (무작위 망·합성 데이터)', '업데이트 1회 드라이런(무작위 망·합성 데이터) 기록·정합성', '텐서 누수', 'RNG 상태', '저장 모델 추론 전후 가중치·해시', 'exp-preserve 정적 가드 검사'],
  notExecuted: { multiUpdateTrainingLoop: 'not_measured — exp-preserve.mjs --instrument 실제 다중 업데이트 학습 루프는 승인된 학습 환경 전까지 미실행', instrumentedVsPlainTrainingEquivalence: 'not_measured — 학습 실행 필요', realPathShares: 'not_measured — 실제 학습 데이터·저장 모델 학습 필요' },
  checks, allPass: checks.every((c) => c.pass), dryrunDir: DRY };
fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
console.log(res.allPass ? '\n전부 통과' : `\n${checks.filter((c) => !c.pass).length}개 실패`); process.exit(res.allPass ? 0 : 1);
