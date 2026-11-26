// 자가진화 엔진 단위 검증 (Node): 신경망 구조·순전파·다운샘플·직렬화, ES 갱신식이 장난감 문제에서 수렴하는지
// 사용: node tests/evo-unit.mjs
import assert from 'node:assert/strict';
import { EvoBrain, EVO_IN, EVO_LAYERS, paramCount, downsampleCamera, buildEvoInput, brainToJSON, brainFromJSON, EVO_CAM_N } from '../src/ai/evoBrain.js';
import { makeGauss } from '../src/ai/evoTrainer.js';

// 1) 구조: 818 → 64 → 32 → 3, 파라미터 약 5.5만
assert.equal(EVO_IN, 818);
assert.deepEqual(EVO_LAYERS, [818, 64, 32, 3]);
assert.equal(paramCount(), 818 * 64 + 64 + 64 * 32 + 32 + 32 * 3 + 3);
console.log('입력', EVO_IN, '파라미터', paramCount());

// 2) 순전파 = 직접 계산한 행렬곱과 일치
const g = makeGauss(7);
const p = EvoBrain.randomParams(g);
const br = new EvoBrain(p);
const x = Float32Array.from({ length: EVO_IN }, () => g());
const ref = (() => {
  let inp = Array.from(x), o = 0;
  for (let l = 0; l < 3; l++) {
    const nin = EVO_LAYERS[l], nout = EVO_LAYERS[l + 1], out = [];
    for (let j = 0; j < nout; j++) { let s = p[o + nin * nout + j]; for (let i = 0; i < nin; i++) s += p[o + j * nin + i] * inp[i]; out.push(Math.tanh(s)); }
    o += nin * nout + nout; inp = out;
  }
  return inp;
})();
const y = br.forward(x);
for (let j = 0; j < 3; j++) assert.ok(Math.abs(y[j] - ref[j]) < 1e-5, `순전파 불일치 ${y[j]} vs ${ref[j]}`);
const a = br.act(x);
assert.ok(a.throttle >= 0 && a.brake >= 0 && Math.abs(a.steer) <= 1);

// 3) 다운샘플: 4×4 블록 평균, 행 순서 유지
const img = new Uint8Array(64 * 64 * 3);
for (let yy = 0; yy < 64; yy++) for (let xx = 0; xx < 64; xx++) { const q = (yy * 64 + xx) * 3; img[q] = xx < 32 ? 255 : 0; img[q + 1] = yy < 4 ? 255 : 0; img[q + 2] = 51; }
const ds = downsampleCamera(img, new Float32Array(768));
assert.ok(Math.abs(ds[0] - 1) < 1e-6 && Math.abs(ds[1] - 1) < 1e-6 && Math.abs(ds[2] - 0.2) < 1e-6);
assert.ok(Math.abs(ds[(0 * 16 + 15) * 3]) < 1e-6);            // 오른쪽 블록 R = 0
assert.ok(Math.abs(ds[(1 * 16 + 0) * 3 + 1]) < 1e-6);         // 두 번째 행 G = 0
const obs = { image: img, vec: Float32Array.from({ length: 200 }, (_, i) => i / 200), imu: { speed: 7.5 } };
const xin = buildEvoInput(obs, -1);
assert.equal(xin[EVO_CAM_N], 0); assert.ok(Math.abs(xin[EVO_CAM_N + 47] - 47 / 200) < 1e-6);
assert.ok(Math.abs(xin[816] - 0.5) < 1e-6); assert.equal(xin[817], -1);

// 4) 직렬화 왕복
const back = brainFromJSON(JSON.parse(JSON.stringify(brainToJSON(p, { score: 1 }))));
assert.equal(back.length, p.length); for (let i = 0; i < p.length; i += 997) assert.equal(back[i], p[i]);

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
