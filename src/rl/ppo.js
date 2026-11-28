// ============================================================================
//  V3 PPO 핵심 (TensorFlow.js + 순수 JS 추론)
//  - Actor: OBS → 64 → 64 → 2 (tanh 은닉), 학습 가능한 로그 표준편차 / Critic: OBS → 64 → 64 → 1
//  - 롤아웃 추론은 순수 JS(JSPolicy, 가중치 캐시) → 매 스텝 텐서 할당 없음
//  - 학습: BC 사전학습(MSE) · Critic 웜업(Actor 동결) · PPO(클리핑) + BC 정책 KL 앵커 + 교관 샘플 BC 보조 손실
//  - 모든 학습 연산은 tf.tidy 안에서 → 텐서 누수 없음 (단위 테스트로 확인)
// ============================================================================
import * as tf from '@tensorflow/tfjs';

export const HID = 64;
const LOG2PI = Math.log(2 * Math.PI);

// --------------------------------------------------------------- JS 추론 ----
export class JSPolicy {
  // layers: [{ W: Float32Array(in*out, 행 = 입력), b: Float32Array(out), act: 'tanh'|null }]
  constructor(layers, logStd = null) { this.layers = layers; this.logStd = logStd; this.bufs = layers.map((l) => new Float32Array(l.b.length)); }
  forward(x) {
    let inp = x;
    this.layers.forEach((l, li) => {
      const nOut = l.b.length, nIn = l.W.length / nOut, out = this.bufs[li];
      for (let j = 0; j < nOut; j++) out[j] = l.b[j];
      for (let i = 0; i < nIn; i++) { const xi = inp[i]; if (xi === 0) continue; const row = i * nOut; for (let j = 0; j < nOut; j++) out[j] += xi * l.W[row + j]; }
      if (l.act === 'tanh') for (let j = 0; j < nOut; j++) out[j] = Math.tanh(out[j]);
      inp = out;
    });
    return inp;
  }
}
function denseLayers(model) {
  const ws = model.getWeights(), out = [];
  for (let i = 0; i < ws.length; i += 2) out.push({ W: ws[i].dataSync().slice(), b: ws[i + 1].dataSync().slice(), act: i + 2 < ws.length ? 'tanh' : null });
  return out;
}

// seed가 있으면 초기 가중치를 재현 가능하게 (같은 시드 = 같은 초기화)
function mlp(nIn, nOut, name, seed = null, hid = HID) {
  const g = (k) => (seed === null ? {} : { seed: seed * 7 + k });
  return tf.sequential({ name, layers: [
    tf.layers.dense({ inputShape: [nIn], units: hid, activation: 'tanh', kernelInitializer: tf.initializers.glorotUniform(g(1)) }),
    tf.layers.dense({ units: hid, activation: 'tanh', kernelInitializer: tf.initializers.glorotUniform(g(2)) }),
    tf.layers.dense({ units: nOut, kernelInitializer: tf.initializers.randomNormal({ stddev: 0.01, ...g(3) }) }),
  ] });
}
// 재현 가능한 난수 (mulberry32). 셔플·BC 보조 표본 추출에 사용
function seededRand(seed) { let t = seed >>> 0; return () => { t = (t + 0x6d2b79f5) >>> 0; let r = Math.imul(t ^ (t >>> 15), t | 1); r ^= r + Math.imul(r ^ (r >>> 7), r | 61); return ((r ^ (r >>> 14)) >>> 0) / 4294967296; }; }

// 가우시안 로그 확률 (차원 합) / KL(N(μ,σ) ‖ N(μ_b,σ_b))
function logProb(mu, logStd, a) {
  return tf.tidy(() => tf.sum(tf.sub(tf.mul(-0.5, tf.square(tf.div(tf.sub(a, mu), tf.exp(logStd)))), tf.add(logStd, 0.5 * LOG2PI)), 1));
}
function klToRef(mu, logStd, muRef, logStdRef) {
  return tf.tidy(() => {
    const v = tf.exp(tf.mul(2, logStd)), vr = Math.exp(2 * logStdRef);
    return tf.sum(tf.sub(tf.add(tf.sub(logStdRef, logStd), tf.div(tf.add(v, tf.square(tf.sub(mu, muRef))), 2 * vr)), 0.5), 1);
  });
}

// 전역 기울기 노름 클리핑 후 적용
function applyClipped(opt, grads, maxNorm) {
  const keys = Object.keys(grads);
  const gn = Math.sqrt(keys.reduce((s, k) => s + tf.sum(tf.square(grads[k])).dataSync()[0], 0));
  const sc = Math.min(1, maxNorm / (gn + 1e-8));
  opt.applyGradients(Object.fromEntries(keys.map((k) => [k, tf.mul(grads[k], sc)])));
  return gn;
}

export class ActorCritic {
  constructor(obsN, actN, opts = {}) {
    this.obsN = obsN; this.actN = actN;
    // 비대칭 Actor-Critic: Critic만 특권 상태(privN차원)를 추가로 받는다. Actor 입력은 언제나 obsN(물리 센서)뿐
    this.privN = opts.privN ?? 0;
    this.seed = opts.seed ?? null; this.rand = this.seed === null ? Math.random : seededRand(this.seed);
    this.hid = opts.hid ?? HID;   // 은닉층 폭 (기본 64)
    this.actor = mlp(obsN, actN, 'actor', this.seed, this.hid); this.critic = mlp(obsN + this.privN, 1, 'critic', this.seed === null ? null : this.seed + 1, this.hid);
    this._cin = new Float32Array(obsN + this.privN);
    this.logStd = tf.variable(tf.fill([actN], opts.logStd0 ?? -1.2), true, 'logStd_' + (ActorCritic._uid = (ActorCritic._uid || 0) + 1));   // 인스턴스마다 고유 이름 (여러 개 동시 생성 가능)
    this.optA = tf.train.adam(opts.lrActor ?? 1e-4); this.optC = tf.train.adam(opts.lrCritic ?? 1e-3); this.optBC = tf.train.adam(opts.lrBC ?? 1e-3);
    this.sync();
  }
  aVars() { return [...this.actor.trainableWeights.map((w) => w.val), this.logStd]; }
  // P10 계측 훅 (기본 null = 아무것도 하지 않음). 최적화 단계 전후에 호출되며 값을 읽기만 한다 — 계산·난수 소비 변화 없음
  //  경로 이름: 'bc' | 'critic' | 'ppo_actor' | 'logstd_clamp' | 'aux:<tag>'
  _hook(when, path, info) { if (this.hooks) this.hooks[when](path, info); }
  cVars() { return this.critic.trainableWeights.map((w) => w.val); }
  // 학습 후 JS 추론용 가중치 갱신
  sync() { this.pi = new JSPolicy(denseLayers(this.actor)); this.vf = new JSPolicy(denseLayers(this.critic)); this.logStdArr = this.logStd.dataSync().slice(); }
  // 가치 추정 (학습 전용). priv는 privN > 0일 때만 사용
  value(obs, priv = null) {
    if (!this.privN) return this.vf.forward(obs)[0];
    this._cin.set(obs, 0); this._cin.set(priv, this.obsN);
    return this.vf.forward(this._cin)[0];
  }
  // 내보낸 Actor(JSON)에서 이어 학습
  loadActor(o) {
    const ws = o.layers.flatMap((l) => [tf.tensor2d(unb64(l.W), [l.in, l.out]), tf.tensor1d(unb64(l.b))]);
    this.actor.setWeights(ws); ws.forEach((t) => t.dispose());
    this.logStd.assign(tf.tensor1d(Float32Array.from(o.logStd)));
    this.sync();
  }

  // BC 사전학습: 관측(정규화) → 전문가 행동, MSE
  bcFit(obs, act, { epochs = 20, batch = 256, onEpoch } = {}) {
    const N = act.length / this.actN, idx = Array.from({ length: N }, (_, i) => i);
    const hist = [];
    for (let e = 0; e < epochs; e++) {
      for (let i = N - 1; i > 0; i--) { const j = Math.floor(this.rand() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      let sum = 0, nb = 0;
      for (let b = 0; b + batch <= N; b += batch) {
        const xo = new Float32Array(batch * this.obsN), ya = new Float32Array(batch * this.actN);
        for (let k = 0; k < batch; k++) { const r = idx[b + k]; xo.set(obs.subarray(r * this.obsN, (r + 1) * this.obsN), k * this.obsN); ya.set(act.subarray(r * this.actN, (r + 1) * this.actN), k * this.actN); }
        sum += tf.tidy(() => {
          const X = tf.tensor2d(xo, [batch, this.obsN]), Y = tf.tensor2d(ya, [batch, this.actN]);
          const { value, grads } = tf.variableGrads(() => tf.mean(tf.square(tf.sub(this.actor.apply(X), Y))), this.actor.trainableWeights.map((w) => w.val));
          this._hook('before', 'bc');
          const gn = applyClipped(this.optBC, grads, 1.0), lv = value.dataSync()[0];
          this._hook('after', 'bc', { gradNorm: gn, loss: lv });
          return lv;
        });
        nb++;
      }
      hist.push(sum / nb); if (onEpoch) onEpoch(e, sum / nb);
    }
    this.sync();
    return hist;
  }

  // PPO 업데이트. buf: { obs, act, logp, adv, ret, muRef, n }, bc: { obs, act, n } (교관 샘플) | null
  update(buf, { epochs = 6, batch = 256, clip = 0.2, critOnly = false, klBeta = 0, logStdRef = -1.2, bcBeta = 0, bc = null, targetKL = 0.02, entCoef = 0 } = {}) {
    const N = buf.n, O = this.obsN, A = this.actN, P = this.privN, idx = Array.from({ length: N }, (_, i) => i);
    let stats = { pg: 0, vf: 0, kl: 0, ent: 0, nb: 0, approxKL: 0, stopped: false };
    for (let e = 0; e < epochs && !stats.stopped; e++) {
      for (let i = N - 1; i > 0; i--) { const j = Math.floor(this.rand() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      let epochKL = 0, nbE = 0;
      for (let b = 0; b + batch <= N; b += batch) {
        const xo = new Float32Array(batch * O), xa = new Float32Array(batch * A), xl = new Float32Array(batch), xadv = new Float32Array(batch), xret = new Float32Array(batch), xmu = new Float32Array(batch * A), xp = P ? new Float32Array(batch * P) : null;
        for (let k = 0; k < batch; k++) {
          const r = idx[b + k];
          xo.set(buf.obs.subarray(r * O, (r + 1) * O), k * O); xa.set(buf.act.subarray(r * A, (r + 1) * A), k * A); xmu.set(buf.muRef.subarray(r * A, (r + 1) * A), k * A);
          xl[k] = buf.logp[r]; xadv[k] = buf.adv[r]; xret[k] = buf.ret[r];
          if (P) xp.set(buf.priv.subarray(r * P, (r + 1) * P), k * P);
        }
        const out = tf.tidy(() => {
          const X = tf.tensor2d(xo, [batch, O]), Ac = tf.tensor2d(xa, [batch, A]), Lp0 = tf.tensor1d(xl), Adv = tf.tensor1d(xadv), Ret = tf.tensor1d(xret), MuR = tf.tensor2d(xmu, [batch, A]);
          // Critic (비대칭: 관측 + 특권 상태). 특권 상태는 여기서만 쓰이고 Actor 그래프에는 들어가지 않는다
          const Xc = P ? tf.concat([X, tf.tensor2d(xp, [batch, P])], 1) : X;
          const cg = tf.variableGrads(() => tf.mean(tf.square(tf.sub(tf.squeeze(this.critic.apply(Xc), [1]), Ret))), this.cVars());
          this._hook('before', 'critic');
          const gnC = applyClipped(this.optC, cg.grads, 0.5);
          this._hook('after', 'critic', { gradNorm: gnC });
          if (critOnly) return { vf: cg.value.dataSync()[0], pg: 0, kl: 0, ak: 0, gnC };
          // Actor: 클리핑 대리 손실 + KL 앵커(BC 정책) + 교관 샘플 BC 보조 손실
          let akl = 0, klv = 0;
          const ag = tf.variableGrads(() => {
            const mu = this.actor.apply(X), lp = logProb(mu, this.logStd, Ac);
            const ratio = tf.exp(tf.sub(lp, Lp0));
            const pg = tf.neg(tf.mean(tf.minimum(tf.mul(ratio, Adv), tf.mul(tf.clipByValue(ratio, 1 - clip, 1 + clip), Adv))));
            akl = tf.mean(tf.sub(Lp0, lp)).dataSync()[0];
            let loss = pg;
            // 엔트로피 보너스 (SB3 ent_coef): 가우시안 엔트로피 = Σ logσ + 상수
            if (entCoef > 0) loss = tf.sub(loss, tf.mul(entCoef, tf.sum(this.logStd)));
            if (klBeta > 0) { const kl = tf.mean(klToRef(mu, this.logStd, MuR, logStdRef)); klv = kl.dataSync()[0]; loss = tf.add(loss, tf.mul(klBeta, kl)); }
            if (bcBeta > 0 && bc && bc.n >= 16) {
              const m = Math.min(bc.n, 64), bo = new Float32Array(m * O), ba = new Float32Array(m * A);
              for (let q = 0; q < m; q++) { const r = Math.floor(this.rand() * bc.n); bo.set(bc.obs.subarray(r * O, (r + 1) * O), q * O); ba.set(bc.act.subarray(r * A, (r + 1) * A), q * A); }
              loss = tf.add(loss, tf.mul(bcBeta, tf.mean(tf.square(tf.sub(this.actor.apply(tf.tensor2d(bo, [m, O])), tf.tensor2d(ba, [m, A]))))));
            }
            return loss;
          }, this.aVars());
          this._hook('before', 'ppo_actor');
          const gnA = applyClipped(this.optA, ag.grads, 0.5);
          this._hook('after', 'ppo_actor', { gradNorm: gnA, loss: ag.value.dataSync()[0], klAnchor: klv, approxKL: akl });
          return { vf: cg.value.dataSync()[0], pg: ag.value.dataSync()[0], kl: klv, ak: akl, gnC, gnA };
        });
        stats.vf += out.vf; stats.pg += out.pg; stats.kl += out.kl; stats.nb++; epochKL += out.ak; nbE++;
        stats.gradNormCritic = (stats.gradNormCritic || 0) + out.gnC; if (out.gnA !== undefined) { stats.gradNormActor = (stats.gradNormActor || 0) + out.gnA; stats.nbA = (stats.nbA || 0) + 1; }
      }
      stats.approxKL = epochKL / Math.max(1, nbE);
      if (!critOnly && stats.approxKL > targetKL) stats.stopped = true;   // 근사 KL 초과 시 조기 종료
      stats.epochs = e + 1;
    }
    // 로그 표준편차 하한 (탐색 소멸 방지)
    this._hook('before', 'logstd_clamp');
    tf.tidy(() => this.logStd.assign(tf.maximum(this.logStd, -2.5)));
    this._hook('after', 'logstd_clamp', {});
    this.sync();
    for (const k of ['pg', 'vf', 'kl']) stats[k] /= Math.max(1, stats.nb);
    // 계측용 평균 기울기 노름 (반환 필드 추가만, 학습 계산에는 쓰지 않음)
    stats.gradNormCritic = (stats.gradNormCritic || 0) / Math.max(1, stats.nb); stats.gradNormActor = stats.nbA ? stats.gradNormActor / stats.nbA : null;
    return stats;
  }

  // 정책 보존 손실 (PPO와 별도 최적화 단계, PPO 버퍼와 섞지 않음)
  //  mode 'mse': 교사 행동 평균에 대한 MSE (경험 재생: 저장된 교사 성공 주행)
  //  mode 'kl' : KL(교사 ‖ 학생) — 대각 가우시안, 평균과 표준편차 모두 (정책 증류)
  //  obs: B×O 정규화 관측, muT: B×A 교사 평균, logStdT: 교사 log σ (길이 A)
  // tag: 계측용 경로 이름(예: 'fail_normal', 'self', 'replay', 'distill', 'risk'). 계산에는 영향 없음
  auxStep(obs, muT, { mode = 'mse', logStdT = null, coef = 1, lr = 3e-4, tag = mode } = {}) {
    if (!this.optAux) this.optAux = tf.train.adam(lr);
    const B = muT.length / this.actN;
    return tf.tidy(() => {
      const X = tf.tensor2d(obs, [B, this.obsN]), M = tf.tensor2d(muT, [B, this.actN]);
      const vars = mode === 'kl' ? this.aVars() : this.actor.trainableWeights.map((w) => w.val);
      const { value, grads } = tf.variableGrads(() => {
        const mu = this.actor.apply(X);
        if (mode === 'mse') return tf.mul(coef, tf.mean(tf.square(tf.sub(mu, M))));
        const lsT = tf.tensor1d(Float32Array.from(logStdT)), vT = tf.exp(tf.mul(2, lsT)), vS = tf.exp(tf.mul(2, this.logStd));
        const kl = tf.sum(tf.sub(tf.add(tf.sub(this.logStd, lsT), tf.div(tf.add(vT, tf.square(tf.sub(M, mu))), tf.mul(2, vS))), 0.5), 1);
        return tf.mul(coef, tf.mean(kl));
      }, vars);
      this._hook('before', 'aux:' + tag);
      const gn = applyClipped(this.optAux, grads, 0.5), lv = value.dataSync()[0];
      this._hook('after', 'aux:' + tag, { gradNorm: gn, loss: lv, n: B, mode });
      this.lastAux = { tag, loss: lv, gradNorm: gn, n: B };
      return lv;
    });
  }
  afterAux() { this.sync(); }

  // 챔피언 내보내기 (Actor만 · 추론 전용)
  exportActor(meta = {}) {
    const layers = denseLayers(this.actor).map((l) => ({ in: l.W.length / l.b.length, out: l.b.length, act: l.act, W: b64(l.W), b: b64(l.b) }));
    return { format: 'vfsd-ppo-actor-v1', layers, logStd: Array.from(this.logStdArr), ...meta };
  }
  dispose() { this.actor.dispose(); this.critic.dispose(); this.logStd.dispose(); }
}

// 내보낸 Actor → JS 추론 정책
export function policyFromJSON(o) {
  if (!o || o.format !== 'vfsd-ppo-actor-v1') throw new Error('PPO 챔피언 파일이 아닙니다');
  return new JSPolicy(o.layers.map((l) => ({ W: unb64(l.W), b: unb64(l.b), act: l.act })), Float32Array.from(o.logStd));
}

// GAE (순수 JS). done: 종료(부트스트랩 없음), trunc: 시간 초과(다음 상태 가치로 부트스트랩)
export function computeGAE({ rew, val, nextVal, done, trunc, n }, gamma = 0.99, lam = 0.95, adv = new Float32Array(n), ret = new Float32Array(n)) {
  let g = 0;
  for (let t = n - 1; t >= 0; t--) {
    const term = done[t] ? 1 : 0, cut = term || trunc[t];
    const delta = rew[t] + (term ? 0 : gamma * nextVal[t]) - val[t];
    g = delta + (cut ? 0 : gamma * lam * g);
    adv[t] = g; ret[t] = g + val[t];
  }
  return { adv, ret };
}

export function b64(f32) {
  if (typeof Buffer !== 'undefined') return Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength).toString('base64');
  const u8 = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength); let bin = '';
  for (let i = 0; i < u8.length; i += 8192) bin += String.fromCharCode(...u8.subarray(i, i + 8192));
  return btoa(bin);
}
export function unb64(s) {
  if (typeof Buffer !== 'undefined') { const b = Buffer.from(s, 'base64'); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); }
  const bin = atob(s), u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i); return new Float32Array(u8.buffer);
}
