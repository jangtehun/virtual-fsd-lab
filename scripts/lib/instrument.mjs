// ============================================================================
//  P10 학습 계측 모듈 (읽기 전용 측정 — 학습 계산·난수 소비를 바꾸지 않는다)
//   - PathMeter: ActorCritic.hooks에 연결. 최적화 경로('bc' · 'critic' · 'ppo_actor' · 'logstd_clamp' · 'aux:<tag>')마다
//     단계 수, 평균 기울기 노름, 평균 손실, 단계별 가중치 이동량 합, 순 변위(기준 정책 대비), 전체 변위에 대한 기여 비율,
//     고정 탐침 관측에서의 정책 출력 변화량을 개별 집계
//   - Recorder: 업데이트별 JSONL 기록, 주기적 경량 평가(모니터 시드 850000~), 중간 체크포인트(experiments/oss/P10/ 안에만),
//     사용한 학습 시드 기록 및 평가·검증·모니터 시드와의 독립성 검사, 데이터 출처·레벨별 노출량 집계
//  측정 전 지표는 'not_measured'로 기록한다.
// ============================================================================
import fs from 'node:fs';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';
import { DrivingEnv } from '../../src/rl/env.js';
import { OBS_N } from '../../src/rl/obs.js';
import { evalSuite } from './evalSuite.mjs';

export const SEED_RANGES = { train: [1, 800000], val: [500000, 500019], monitor: [850000, 850009], eval: [900000, 900049] };
export const P10_ROOT = path.normalize('experiments/oss/P10') + path.sep;
// 진단 출력 허용 위치 (P11 드라이런 검증 디렉터리 추가). 이 밖에는 쓰지 않는다.
export const DIAG_ROOTS = [P10_ROOT, path.normalize('experiments/oss/P11') + path.sep, path.normalize('experiments/oss/P13') + path.sep];
// 경로 → 최적화기 (ActorCritic 필드명). 학습률은 계측 시점에 최적화기에서 읽는다(없으면 null = 아직 생성 안 됨)
export const PATH_OPT = { bc: 'optBC', critic: 'optC', ppo_actor: 'optA', logstd_clamp: null };
const optOf = (p) => (p.startsWith('aux:') ? 'optAux' : PATH_OPT[p] ?? null);
const NM = 'not_measured';

// 액터 가중치(+ logσ)를 평탄 배열로 (읽기 전용)
export function actorFlat(ac) {
  const parts = ac.actor.getWeights().map((w) => w.dataSync()), ls = ac.logStd.dataSync();
  const n = parts.reduce((a, p) => a + p.length, 0) + ls.length, out = new Float64Array(n);
  let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } out.set(ls, o);
  return out;
}
const norm2 = (v) => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i] * v[i]; return Math.sqrt(s); };
function probeMu(ac, probe) { return tf.tidy(() => ac.actor.apply(tf.tensor2d(probe.data, [probe.n, OBS_N])).dataSync().slice()); }
// 대각 가우시안 KL(a‖b) 탐침 평균 (행동 2차원, logσ는 상태 무관 벡터)
export function gaussKL(muA, lsA, muB, lsB) {
  const A = lsA.length, n = muA.length / A; let s = 0;
  for (let i = 0; i < n; i++) for (let d = 0; d < A; d++) { const va = Math.exp(2 * lsA[d]), vb = Math.exp(2 * lsB[d]), dm = muA[i * A + d] - muB[i * A + d]; s += lsB[d] - lsA[d] + (va + dm * dm) / (2 * vb) - 0.5; }
  return s / n;
}
const meanAbsDiff = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]); return s / a.length; };

export class PathMeter {
  // probe: { data: Float32Array(n·OBS_N) 정규화 관측, n }, ref: 기준 정책 평탄 가중치(actorFlat)
  constructor(ac, probe, ref, { probeEvery = 1 } = {}) {
    this.ac = ac; this.probe = probe; this.ref = ref; this.refNorm = norm2(ref) || 1; this.probeEvery = probeEvery;
    this.paths = {}; this.win = {}; this._b = null;
    this.refMu = probe ? probeMu(ac, probe) : null; this.refLs = Array.from(ac.logStd.dataSync());
    this.hooks = { before: (p) => this._before(p), after: (p, info) => this._after(p, info) };
  }
  _P(p) { return (this.paths[p] ||= { steps: 0, gradNormSum: 0, gradN: 0, lossSum: 0, lossN: 0, stepNormSum: 0, net: new Float64Array(this.ref.length), probeChangeSum: 0, probeN: 0, klStepSum: 0, lr: null, opt: optOf(p) }); }
  _W(p) { return (this.win[p] ||= { steps: 0, gradNormSum: 0, gradN: 0, lossSum: 0, lossN: 0, stepNormSum: 0, probeChangeSum: 0, probeN: 0, klStepSum: 0, extra: {} }); }
  _lr(p) { const o = optOf(p), opt = o ? this.ac[o] : null; return opt && typeof opt.learningRate === 'number' ? opt.learningRate : null; }
  _before(p) {
    const P = this._P(p), doProbe = this.probe && P.steps % this.probeEvery === 0;
    this._b = { p, w: actorFlat(this.ac), mu: doProbe ? probeMu(this.ac, this.probe) : null, ls: doProbe ? Array.from(this.ac.logStd.dataSync()) : null };
  }
  _after(p, info = {}) {
    const b = this._b; this._b = null; if (!b || b.p !== p) return;
    const P = this._P(p), W = this._W(p), w = actorFlat(this.ac);
    let s = 0; for (let i = 0; i < w.length; i++) { const d = w[i] - b.w[i]; P.net[i] += d; s += d * d; }
    const muN = b.mu ? probeMu(this.ac, this.probe) : null, pc = muN ? meanAbsDiff(muN, b.mu) : null, kls = muN ? gaussKL(b.mu, b.ls, muN, Array.from(this.ac.logStd.dataSync())) : null;
    P.lr = this._lr(p);
    for (const X of [P, W]) {
      if (kls !== null) X.klStepSum += kls;
      X.steps++; X.stepNormSum += Math.sqrt(s);
      if (info.gradNorm !== undefined) { X.gradNormSum += info.gradNorm; X.gradN++; }
      if (info.loss !== undefined) { X.lossSum += info.loss; X.lossN++; }
      if (pc !== null) { X.probeChangeSum += pc; X.probeN++; }
    }
    for (const k of ['klAnchor', 'approxKL']) if (info[k] !== undefined) W.extra[k] = (W.extra[k] || 0) + info[k];
  }
  // 현재 가중치 기준 요약. 기여 비율 = (경로 순 변위 · 전체 변위) / ‖전체 변위‖²  (합이 1, 경로 간 상쇄 반영)
  report(reset = false) {
    const cur = actorFlat(this.ac), tot = new Float64Array(cur.length); for (let i = 0; i < cur.length; i++) tot[i] = cur[i] - this.ref[i];
    const tt = tot.reduce((a, x) => a + x * x, 0) || 1, out = { totalRelChange: Math.sqrt(tt) / this.refNorm, klToRefOnProbe: this.refMu ? gaussKL(this.refMu, this.refLs, probeMu(this.ac, this.probe), Array.from(this.ac.logStd.dataSync())) : null, paths: {} };
    for (const [p, P] of Object.entries(this.paths)) {
      let dot = 0; for (let i = 0; i < tot.length; i++) dot += P.net[i] * tot[i];
      out.paths[p] = { steps: P.steps, meanGradNorm: P.gradN ? P.gradNormSum / P.gradN : null, meanLoss: P.lossN ? P.lossSum / P.lossN : null,
        stepMoveRel: P.stepNormSum / this.refNorm, meanStepMoveRel: P.steps ? P.stepNormSum / this.refNorm / P.steps : null, netMoveRel: norm2(P.net) / this.refNorm, shareOfTotal: dot / tt, probeActionChangeSum: P.probeN ? P.probeChangeSum : null, probeKLStepSum: P.probeN ? P.klStepSum : null, probeSteps: P.probeN, optimizer: P.opt, lr: P.lr };
    }
    if (reset) this.paths = {};
    return out;
  }
  // 직전 takeWindow() 이후 구간(보통 업데이트 1회)의 경로별 통계 — 호출 시 초기화
  takeWindow() {
    const out = {};
    for (const [p, W] of Object.entries(this.win)) out[p] = { steps: W.steps, meanGradNorm: W.gradN ? W.gradNormSum / W.gradN : null, meanLoss: W.lossN ? W.lossSum / W.lossN : null,
      stepMoveRel: W.stepNormSum / this.refNorm, probeActionChangeSum: W.probeN ? W.probeChangeSum : null, probeKLStepSum: W.probeN ? W.klStepSum : null, probeSteps: W.probeN, lr: this._lr(p), optimizer: optOf(p), ...Object.fromEntries(Object.entries(W.extra).map(([k, v]) => [k + 'Mean', v / W.steps])) };
    this.win = {}; return out;
  }
}

// 고정 탐침 관측: 정책을 모니터 시드에서 결정론으로 주행하며 수집 (환경 자체 난수만 사용 → 학습 난수와 무관)
export function buildProbe(pi, norm, { levels = [2, 3], seeds = 3, every = 6, max = 512 } = {}) {
  const env = new DrivingEnv(), nb = new Float32Array(OBS_N), rows = [];
  for (const lv of levels) for (let s = 0; s < seeds; s++) {
    let o = env.reset(SEED_RANGES.monitor[0] + s, lv), r, t = 0;
    do { const x = norm.apply(o, nb); if (t++ % every === 0) rows.push(Float32Array.from(x)); r = env.step(Array.from(pi.forward(x))); o = r.obs; } while (!r.done && !r.truncated && rows.length < max * 4);
  }
  const step = Math.max(1, Math.floor(rows.length / max)), pick = rows.filter((_, i) => i % step === 0).slice(0, max), data = new Float32Array(pick.length * OBS_N);
  pick.forEach((x, i) => data.set(x, i * OBS_N));
  return { data, n: pick.length };
}
export function probeActionDelta(piA, piB, probe) {
  let s = 0, st = 0; const xs = new Float32Array(OBS_N);
  for (let i = 0; i < probe.n; i++) { xs.set(probe.data.subarray(i * OBS_N, (i + 1) * OBS_N)); const a = piA.forward(xs), a0 = a[0], a1 = a[1], b = piB.forward(xs); st += Math.abs(a0 - b[0]); s += Math.abs(a1 - b[1]); }
  return { steer: st / probe.n, accel: s / probe.n };
}

export class Recorder {
  constructor(dir, meta = {}) {
    const d = path.normalize(dir) + path.sep;
    if (!DIAG_ROOTS.some((r) => d.startsWith(r))) throw new Error(`계측 출력은 ${DIAG_ROOTS.join(' · ')} 안에만 쓸 수 있습니다: ${dir}`);
    this.dir = dir; fs.mkdirSync(dir, { recursive: true });
    this.seeds = { train: new Set() }; this.expo = {}; this.updates = 0;
    this.manifest = { createdAt: new Date().toISOString(), ...meta, status: 'initialized', metrics: { perUpdate: NM, periodicEval: NM, checkpoints: NM, seedIndependence: NM } };
    this._writeManifest();
    this.log = path.join(dir, 'updates.jsonl');
  }
  _writeManifest() { fs.writeFileSync(path.join(this.dir, 'manifest.json'), JSON.stringify(this.manifest, null, 1)); }
  trackSeed(s, kind = 'train') { (this.seeds[kind] ||= new Set()).add(s); return s; }
  // 데이터 출처·레벨별 노출량 (표본이 실제로 학습 배치에 들어간 횟수)
  expose(source, level, n = 1) { const k = `${source}|${level}`; this.expo[k] = (this.expo[k] || 0) + n; }
  logUpdate(rec) { fs.appendFileSync(this.log, JSON.stringify({ ...rec, exposureCumulative: { ...this.expo } }) + '\n'); this.updates++; this.manifest.metrics.perUpdate = 'measured'; }
  periodicEval(u, pi, norm, { levels = [2, 3, 5], n = SEED_RANGES.monitor[1] - SEED_RANGES.monitor[0] + 1 } = {}) {
    const ev = evalSuite(pi, norm, levels, n, SEED_RANGES.monitor[0]), row = { u, monitorSeeds: SEED_RANGES.monitor, levels: {} };
    for (const lv of levels) { const r = ev[lv]; row.levels[lv] = { completion: r.completion, collision: r.collisionRate, departure: r.departureRate, redViolRate: r.redViolRate, stall: (r.reasons.stall || 0) / r.n, laneErrCm: r.laneErrCm }; }
    fs.appendFileSync(path.join(this.dir, 'periodic-eval.jsonl'), JSON.stringify(row) + '\n'); this.manifest.metrics.periodicEval = 'measured';
    return row;
  }
  checkpoint(u, actorJSON) {
    const f = path.join(this.dir, u < 0 ? 'ckpt-start.json' : `ckpt-u${String(u).padStart(3, '0')}.json`);   // u = −1: 학습 시작 전
    if (!DIAG_ROOTS.some((r) => path.normalize(f).startsWith(r))) throw new Error('체크포인트 경로 오류');
    if (fs.existsSync(f)) throw new Error(`체크포인트 덮어쓰기 금지: ${f}`);
    fs.writeFileSync(f, JSON.stringify(actorJSON)); this.manifest.metrics.checkpoints = 'measured'; return f;
  }
  seedIndependence() { const r = checkSeedIndependence([...this.seeds.train]); this.manifest.seedIndependence = r; this.manifest.metrics.seedIndependence = 'measured'; return r; }
  finish(extra = {}) { Object.assign(this.manifest, extra, { status: 'finished', finishedAt: new Date().toISOString(), updatesLogged: this.updates }); this._writeManifest(); }
}

// 학습 시드 목록이 평가·검증·모니터 범위와 겹치는지
export function checkSeedIndependence(train) {
  const inR = (s, [a, b]) => s >= a && s <= b, res = { nTrain: train.length };
  for (const k of ['val', 'monitor', 'eval']) res[`overlap_${k}`] = train.filter((s) => inR(s, SEED_RANGES[k])).length;
  res.outOfTrainRange = train.filter((s) => !inR(s, SEED_RANGES.train)).length;
  res.ok = res.overlap_val === 0 && res.overlap_monitor === 0 && res.overlap_eval === 0 && res.outOfTrainRange === 0;
  return res;
}
