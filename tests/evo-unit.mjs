// 자가진화 v3 엔진 단위 검증 (입력 270) (Node): 신경망 구조·단계별 입력·순전파·다운샘플·직렬화·가중치 계승, ES 갱신식 수렴
// 사용: node tests/evo-unit.mjs
import assert from 'node:assert/strict';
import { EvoBrain, EVO_IN, EVO_LAYERS, SEG, paramCount, downsampleCamera, cropTele, buildEvoInput, brainToJSON, brainFromJSON, trainableIndices, migrateV2, V2_LAYERS, f32ToB64 } from '../src/ai/evoBrain.js';
import { makeGauss, EvoTrainer, EvoEpisode } from '../src/ai/evoTrainer.js';
import { STAGES } from '../src/ai/scenarios.js';

// 1) 구조: 270 → 64 → 32 → 3, 입력 묶음 배치 (카메라 8×8 흑백 64 · 망원 신호 6×6 RGB 108)
assert.equal(EVO_IN, 270);
assert.deepEqual(EVO_LAYERS, [270, 64, 32, 3]);
assert.deepEqual(SEG.ranging, [0, 48]); assert.deepEqual(SEG.camera, [50, 114]); assert.deepEqual(SEG.tele, [114, 222]); assert.deepEqual(SEG.delta, [222, 270]);
assert.equal(trainableIndices(STAGES[2].inputs).length, paramCount());   // 2a단계: 모든 입력 활성 = 19,523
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
const ds = downsampleCamera(img, new Float32Array(64));
// 8×8 블록 휘도: 첫 블록(행 0~7, 열 0~7) = R 255 · G 255(4행)/0(4행) · B 51 → (0.299·255 + 0.587·127.5 + 0.114·51)/255
assert.ok(Math.abs(ds[0] - (0.299 * 255 + 0.587 * 127.5 + 0.114 * 51) / 255) < 1e-6, '흑백 다운샘플 ' + ds[0]);
assert.ok(Math.abs(ds[7] - (0.587 * 127.5 + 0.114 * 51) / 255) < 1e-6);   // 오른쪽 블록: R 0
// 망원 신호 창 6×6 최댓값 풀링: 1픽셀 불빛이 블록 값으로 그대로 남아야 함
{
  const im = new Uint8Array(64 * 64 * 3 + 32 * 32 * 3), base = 64 * 64 * 3;
  im[base + (7 * 32 + 20) * 3] = 250;   // 행 7, 열 20에 빨간 점 1개
  const t = cropTele(im, new Float32Array(108), 0);
  const blk = (Math.floor(7 / 3) * 6 + Math.floor(20 / (32 / 6))) * 3;
  assert.ok(Math.abs(t[blk] - 250 / 255) < 1e-6 && t.filter((v) => v > 0).length === 1, '최댓값 풀링');
}
const r = Float32Array.from({ length: 48 }, (_, i) => i / 48), pr = Float32Array.from({ length: 48 }, () => 0.1);
const xin = buildEvoInput({ ranging: r, prevRanging: pr, speed: 7.5, navTurn: -1, image: img }, STAGES[3].inputs);
assert.ok(Math.abs(xin[47] - 47 / 48) < 1e-6 && Math.abs(xin[48] - 0.5) < 1e-6 && xin[49] === -1);
assert.ok(Math.abs(xin[SEG.delta[0] + 10] - (10 / 48 - 0.1)) < 1e-6);
assert.ok(Math.abs(xin[SEG.camera[0]] - ds[0]) < 1e-6);
const x1 = buildEvoInput({ ranging: r, prevRanging: pr, speed: 7.5, navTurn: -1, image: img }, STAGES[1].inputs);
assert.equal(x1[49], 0); assert.equal(x1[SEG.camera[0]], 0); assert.ok(Math.abs(x1[SEG.delta[0] + 10] - (10 / 48 - 0.1)) < 1e-6);

// 4) 직렬화 왕복 + 구버전 파일 거부
const back = brainFromJSON(JSON.parse(JSON.stringify(brainToJSON(p, { stage: 2 }))));
for (let i = 0; i < p.length; i += 997) assert.equal(back[i], p[i]);
assert.throws(() => brainFromJSON({ format: 'vfsd-evo-brain' }), /구버전/);

// 4b) v2(1298입력) → v3 변환: 1단계 입력(ranging·speed·nav·delta) 열과 은닉층이 그대로 → 같은 입력에서 출력 동일
{
  const g2 = makeGauss(21), n2 = 1298, p2 = new Float32Array(V2_LAYERS[0] * 64 + 64 + 64 * 32 + 32 + 32 * 3 + 3);
  for (let j = 0; j < 64; j++) for (const [a, b] of [[0, 50], [1250, 1298]]) for (let i = a; i < b; i++) p2[j * n2 + i] = g2() * 0.1;
  for (let i = n2 * 64; i < p2.length; i++) p2[i] = g2() * 0.2;
  const { params: p3, dropped } = migrateV2(p2);
  assert.equal(dropped, 0);
  const x2 = new Float32Array(n2), x3 = new Float32Array(EVO_IN);
  for (let i = 0; i < 50; i++) { x2[i] = x3[i] = g2(); }
  for (let i = 0; i < 48; i++) { x2[1250 + i] = x3[222 + i] = g2(); }
  const y2 = new EvoBrain(p2, null, V2_LAYERS).forward(x2), y3 = new EvoBrain(p3).forward(x3);
  for (let j = 0; j < 3; j++) assert.ok(Math.abs(y2[j] - y3[j]) < 1e-6, 'v2→v3 변환 출력 불일치');
  assert.deepEqual(Array.from(brainFromJSON({ format: 'vfsd-evo-brain-v2', params: f32ToB64(p2) })), Array.from(p3));
}

// 5) 결정론: 같은 시드 → 같은 결과
const e = (sd) => { const ep = new EvoEpisode(p1, sd, 1, null); while (!ep.run(300)); return ep.result(); };
assert.equal(e(1234).score, e(1234).score);

// 6) 승격: 평균 θ 계승, 새 입력 열 0 → 같은 입력에서 출력 동일
{
  const tr = new EvoTrainer(null, async () => []);
  tr.theta = p1.slice();
  const before = new EvoBrain(tr.theta.slice(), STAGES[1].inputs).forward(x1.slice()).slice();
  tr.seedStage(2, tr.theta.slice());   // 1단계 → 2a단계 계승
  assert.equal(tr.stage, 2);
  const xs2 = buildEvoInput({ ranging: r, prevRanging: pr, speed: 7.5, navTurn: -1, image: img }, STAGES[2].inputs);
  const after = new EvoBrain(tr.theta.slice(), STAGES[2].inputs).forward(xs2);
  for (let j = 0; j < 3; j++) assert.ok(Math.abs(before[j] - after[j]) < 1e-6, '승격 직후 출력이 달라짐');
  assert.ok(tr.idx.length > trainableIndices(STAGES[1].inputs).length);
}

// 6b) 2a단계 출발 엄격도 0.5: 새로 시작하든, 엄격도 0으로 저장된 진행분을 이어받든 0.5 이상
{
  const tr = new EvoTrainer(null, async () => []);
  tr.seedStage(2, p1.slice());
  assert.equal(tr.harsh, STAGES[2].strictStart);
  const st = tr.serialize(); st.harsh = 0; st.rampStreak = 3;
  const tr2 = new EvoTrainer(null, async () => []); tr2.deserialize(st);
  assert.equal(tr2.stage, 2); assert.equal(tr2.harsh, 0.5); assert.equal(tr2.rampStreak, 3);
  st.harsh = 0.8; const tr3 = new EvoTrainer(null, async () => []); tr3.deserialize(st); assert.equal(tr3.harsh, 0.8);   // 더 엄격했으면 유지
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
