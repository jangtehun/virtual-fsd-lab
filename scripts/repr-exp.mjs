// ============================================================================
//  표현력 실험 (L3 병목 가설 검증): 같은 데이터 시드 · 같은 BC + DAgger 예산에서 정책 입력/크기만 바꿈
//   --hid 64|256        은닉층 폭
//   --hist 0|1          1이면 관측에 1초·2초 전 프레임(45×2)을 덧붙임 (openpilot의 시간 문맥 아이디어; 물리 센서 값만)
//  평가: 블라인드 50시드 L3(학습 도시) · L5(미학습 변형 도시), 교관·전문가 OFF
//  사용: node scripts/repr-exp.mjs --hid 256 --hist 1 [--bc 40000] [--rounds 3] [--rs 30000]
// ============================================================================
import * as tf from '@tensorflow/tfjs';
import { DrivingEnv, ACT_N } from '../src/rl/env.js';
import { OBS_N, FRAME_N, ObsNorm } from '../src/rl/obs.js';
import { ActorCritic } from '../src/rl/ppo.js';
import { RNG } from '../src/util/math.js';

await tf.setBackend('cpu');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? Number(process.argv[i + 1]) : d; };
const HIDN = arg('hid', 64), HIST = arg('hist', 0), NBC = arg('bc', 40000), ROUNDS = arg('rounds', 3), RS = arg('rs', 30000), NEVAL = arg('eval', 50);
const IN = OBS_N + (HIST ? 2 * FRAME_N : 0), LAGS = [15, 30];   // 15Hz 결정 → 1초·2초 전
const tag = `hid${HIDN}·hist${HIST}`, T0 = Date.now(), log = (...a) => console.log(`[${tag} ${((Date.now() - T0) / 1000).toFixed(0)}s]`, ...a);

// 관측 확장기: 환경마다 최근 31프레임 링버퍼
class Hist {
  constructor() { this.buf = []; }
  reset() { this.buf = []; }
  aug(o, out = new Float32Array(IN)) {
    out.set(o, 0); if (!HIST) return out;
    this.buf.unshift(o.slice(0, FRAME_N)); if (this.buf.length > 31) this.buf.pop();
    LAGS.forEach((L, k) => out.set(this.buf[Math.min(L, this.buf.length - 1)], OBS_N + k * FRAME_N));
    return out;
  }
}
const rng = new RNG(4242);   // 모든 팔에서 같은 데이터 시드 순서
const seed = () => 1 + rng.int(800000);
const MIX = [[3, 0.7], [1, 0.15], [2, 0.15]];

function collect(n, policy, beta, norm) {
  const X = new Float32Array(n * IN), Y = new Float32Array(n * ACT_N), env = new DrivingEnv(), H = new Hist(), nb = new Float32Array(IN);
  let i = 0;
  for (const [lv, frac] of MIX) {
    const target = Math.round(n * frac); let c = 0, o = env.reset(seed(), lv), nS = 0, nA = 0; H.reset();
    while (c < target && i < n) {
      const raw = H.aug(o), ea = env.expertAct();
      X.set(raw, i * IN); Y.set(ea, i * ACT_N); i++; c++;
      let a;
      if (!policy || rng.next() < beta) { nS = 0.8 * nS + 0.6 * 0.08 * rng.gauss(); nA = 0.8 * nA + 0.6 * 0.15 * rng.gauss(); a = policy ? ea : [ea[0] + nS, ea[1] + nA]; }
      else a = Array.from(policy.forward(norm.apply(raw, nb)));
      const r = env.step(a); o = r.obs;
      if (r.done || r.truncated) { o = env.reset(seed(), lv); H.reset(); }
    }
  }
  return { X: X.subarray(0, i * IN), Y: Y.subarray(0, i * ACT_N), n: i };
}
function evaluate(pi, norm, level) {
  const env = new DrivingEnv(), H = new Hist(), nb = new Float32Array(IN); let ok = 0; const rs = {};
  for (let s = 0; s < NEVAL; s++) {
    let o = env.reset(900000 + s, level), r; H.reset();
    do { r = env.step(Array.from(pi.forward(norm.apply(H.aug(o), nb)))); o = r.obs; } while (!r.done && !r.truncated);
    if (r.info.reason) rs[r.info.reason] = (rs[r.info.reason] || 0) + 1; else ok++;
  }
  return { ok, reasons: rs };
}

const d0 = collect(NBC, null, 1, null);
const norm = new ObsNorm(IN); for (let i = 0; i < d0.n; i++) norm.update(d0.X.subarray(i * IN, (i + 1) * IN)); norm.freeze();
const normAll = (X, n) => { const out = new Float32Array(n * IN); for (let i = 0; i < n; i++) norm.apply(X.subarray(i * IN, (i + 1) * IN), out.subarray(i * IN, (i + 1) * IN)); return out; };
let DX = normAll(d0.X, d0.n), DY = d0.Y.slice(), DN = d0.n;
const ac = new ActorCritic(IN, ACT_N, { hid: HIDN, seed: 11 });
let h = ac.bcFit(DX, DY, { epochs: 10 });
log(`BC ${DN}표본 MSE ${h[h.length - 1].toFixed(4)} · 파라미터 ${ac.actor.countParams()}`);
for (let r = 0; r < ROUNDS; r++) {
  const beta = ROUNDS > 1 ? 0.5 * (1 - r / (ROUNDS - 1)) : 0, d = collect(RS, ac.pi, beta, norm);
  const NX = new Float32Array((DN + d.n) * IN), NY = new Float32Array((DN + d.n) * ACT_N);
  NX.set(DX); NX.set(normAll(d.X, d.n), DN * IN); NY.set(DY); NY.set(d.Y, DN * ACT_N); DX = NX; DY = NY; DN += d.n;
  h = ac.bcFit(DX, DY, { epochs: 4 });
  log(`DAgger ${r + 1}/${ROUNDS} β=${beta.toFixed(2)} · ${DN}표본 MSE ${h[h.length - 1].toFixed(4)}`);
}
const e3 = evaluate(ac.pi, norm, 3), e5 = evaluate(ac.pi, norm, 5);
log(`결과 블라인드 L3 완주 ${e3.ok}/${NEVAL} ${JSON.stringify(e3.reasons)} · L5(미학습 도시) ${e5.ok}/${NEVAL} ${JSON.stringify(e5.reasons)} · 최종 MSE ${h[h.length - 1].toFixed(4)}`);
