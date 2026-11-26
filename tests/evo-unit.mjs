// 자가진화 v2 엔진 단위 검증 (Node): 신경망 구조·단계별 입력·순전파·다운샘플·직렬화·가중치 계승, ES 갱신식 수렴
// 사용: node tests/evo-unit.mjs
import assert from 'node:assert/strict';
import { EvoBrain, EVO_IN, EVO_LAYERS, SEG, paramCount, downsampleCamera, buildEvoInput, brainToJSON, brainFromJSON, trainableIndices } from '../src/ai/evoBrain.js';
import { makeGauss, EvoTrainer, EvoEpisode } from '../src/ai/evoTrainer.js';
import { STAGES } from '../src/ai/scenarios.js';

// 1) 구조: 1298 → 64 → 32 → 3, 입력 묶음 배치
assert.equal(EVO_IN, 1298);
assert.deepEqual(EVO_LAYERS, [1298, 64, 32, 3]);
assert.deepEqual(SEG.ranging, [0, 48]); assert.deepEqual(SEG.camera, [50, 818]); assert.deepEqual(SEG.tele, [818, 1250]); assert.deepEqual(SEG.delta, [1250, 1298]);
assert.equal(trainableIndices(STAGES[1].inputs).length, 97 * 64 + 64 + 64 * 32 + 32 + 32 * 3 + 3);   // 1단계: ranging 48 + speed 1 + delta 48
console.log('입력', EVO_IN, '파라미터', paramCount(), '1단계 활성', trainableIndices(STAGES[1].inputs).length);

// 2) 순전파 = 직접 계산 (활성 열만 계산해도 전체 계산과 같음: 비활성 입력은 0)
const g = makeGauss(7);
const p = EvoBrain.randomParams(g, STAGES[2].inputs);
const full = new EvoBrain(p), part = new EvoBrain(p, STAGES[2].inputs);
const x = new Float32Array(EVO_IN);
for (const k of STAGES[2].inputs) for (let i = SEG[k][0]; i < SEG[k][1]; i++) x[i] = g();
const y1 = Array.from(full.forward(x)), y2 = Array.from(part.forward(x));
for (let j = 0; j < 3; j++) assert.ok(Math.abs(y1[j] - y2[j]) < 1e-5);
// 비활성 입력 열의 초기 가중치 = 0
const p1 = EvoBrain.randomParams(makeGauss(3), STAGES[1].inputs);
for (let j = 0; j < 64; j++) for (let i = SEG.nav[0]; i < SEG.tele[1]; i++) assert.equal(p1[j * EVO_IN + i], 0);

// 3) 다운샘플·입력 구성
const img = new Uint8Array(64 * 64 * 3 + 32 * 32 * 3);
for (let yy = 0; yy < 64; yy++) for (let xx = 0; xx < 64; xx++) { const q = (yy * 64 + xx) * 3; img[q] = xx < 32 ? 255 : 0; img[q + 1] = yy < 4 ? 255 : 0; img[q + 2] = 51; }
const ds = downsampleCamera(img, new Float32Array(768));
assert.ok(Math.abs(ds[0] - 1) < 1e-6 && Math.abs(ds[1] - 1) < 1e-6 && Math.abs(ds[2] - 0.2) < 1e-6);
const r = Float32Array.from({ length: 48 }, (_, i) => i / 48), pr = Float32Array.from({ length: 48 }, () => 0.1);
const xin = buildEvoInput({ ranging: r, prevRanging: pr, speed: 7.5, navTurn: -1, image: img }, STAGES[3].inputs);
assert.ok(Math.abs(xin[47] - 47 / 48) < 1e-6 && Math.abs(xin[48] - 0.5) < 1e-6 && xin[49] === -1);
assert.ok(Math.abs(xin[SEG.delta[0] + 10] - (10 / 48 - 0.1)) < 1e-6);
const x1 = buildEvoInput({ ranging: r, prevRanging: pr, speed: 7.5, navTurn: -1, image: img }, STAGES[1].inputs);
assert.equal(x1[49], 0); assert.equal(x1[SEG.camera[0]], 0); assert.ok(Math.abs(x1[SEG.delta[0] + 10] - (10 / 48 - 0.1)) < 1e-6);

// 4) 직렬화 왕복 + 구버전 파일 거부
const back = brainFromJSON(JSON.parse(JSON.stringify(brainToJSON(p, { stage: 2 }))));
for (let i = 0; i < p.length; i += 997) assert.equal(back[i], p[i]);
assert.throws(() => brainFromJSON({ format: 'vfsd-evo-brain' }), /구버전/);

// 5) 결정론: 같은 시드 → 같은 결과
const e = (sd) => { const ep = new EvoEpisode(p1, sd, 1, null); while (!ep.run(300)); return ep.result(); };
assert.equal(e(1234).score, e(1234).score);

// 6) 승격: 평균 θ 계승, 새 입력 열 0 → 같은 입력에서 출력 동일
{
  const tr = new EvoTrainer(null, async () => []);
  tr.theta = p1.slice();
  const before = new EvoBrain(tr.theta.slice(), STAGES[1].inputs).forward(x1.slice()).slice();
  tr.promote();
  assert.equal(tr.stage, 2);
  const xs2 = buildEvoInput({ ranging: r, prevRanging: pr, speed: 7.5, navTurn: -1, image: img }, STAGES[2].inputs);
  const after = new EvoBrain(tr.theta.slice(), STAGES[2].inputs).forward(xs2);
  for (let j = 0; j < 3; j++) assert.ok(Math.abs(before[j] - after[j]) < 1e-6, '승격 직후 출력이 달라짐');
  assert.ok(tr.idx.length > trainableIndices(STAGES[1].inputs).length);
}

// 5) ES 갱신식(대칭 변이 + centered rank + Adam)이 장난감 목적함수 f(θ) = -|θ - θ*|² 에서 수렴
{
  const n = 50, N = 24, sigma = 0.08, lr = 0.03, target = Float32Array.from({ length: n }, () => g());
  let th = new Float32Array(n); const m = new Float32Array(n), v = new Float32Array(n);
  const f = (q) => -q.reduce((s, qi, i) => s + (qi - target[i]) ** 2, 0);
  const f0 = f(th);
  for (let t = 1; t <= 400; t++) {
    const eps = Array.from({ length: N / 2 }, () => Float32Array.from({ length: n }, () => g()));
    const fit = []; for (let k = 0; k < N; k++) { const e = eps[k >> 1], s = k & 1 ? -1 : 1; fit.push(f(th.map((x0, i) => x0 + s * sigma * e[i]))); }
    const order = [...fit.keys()].sort((a2, b2) => fit[a2] - fit[b2]), u = new Array(N); order.forEach((k, r) => { u[k] = r / (N - 1) - 0.5; });
    const grad = new Float32Array(n); for (let q = 0; q < N / 2; q++) { const c = (u[2 * q] - u[2 * q + 1]) / (N * sigma); for (let i = 0; i < n; i++) grad[i] += c * eps[q][i]; }
    for (let i = 0; i < n; i++) { m[i] = 0.9 * m[i] + 0.1 * grad[i]; v[i] = 0.999 * v[i] + 0.001 * grad[i] ** 2; th[i] += (lr * m[i] / (1 - 0.9 ** t)) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8); }
  }
  console.log('ES 장난감 문제: f 초기', f0.toFixed(2), '→ 400세대 후', f(th).toFixed(3));
  assert.ok(f(th) > f0 * 0.02, 'ES가 수렴하지 않음');
}
console.log('evo-unit: 모두 통과');
