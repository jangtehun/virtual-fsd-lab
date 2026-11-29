// 검출력 분석 (학습 없음 · 저장된 도로별 평가 결과만 사용)
//  표본 모집단: 같은 M 계열 절차로 학습된 12개 모델(P13 대조 M 6 + 처리 M+R1 6)의 도로별 종료 원인(L3·L5 × 50도로)
//  가정: 이 12개를 '한 절차의 학습 시드 분포'에서 나온 표본으로 본다(처리 효과가 작다는 P13 결과에 근거 — 결론 불가). 다른 절차(LSTM 등)의 시드 분산은 다를 수 있음
//  방법: 팔 두 개를 각각 n시드로 복원 추출 → 실제 판정 도구(pairedRoadDiff, 시드+도로 계층 부트스트랩)로 CI 계산
//   귀무: 두 팔 같은 모집단 → CI 반폭 분포 · 위양성률. 효과 주입: 처리 팔의 실패 도로를 확률 δ/(1−p)로 성공으로 바꿔 평균 +δ
//  node scripts/oss/power-analysis.mjs → reports/oss_upgrade/data/power.json
import fs from 'node:fs';
import { pairedRoadDiff } from '../lib/rlstats-ext.mjs';
const C = JSON.parse(fs.readFileSync('experiments/oss/P13/phase1/eval/control-M.json', 'utf8')), T = JSON.parse(fs.readFileSync('experiments/oss/P13/phase1/eval/treat.json', 'utf8'));
const pool = [...Object.values(C.models), ...Object.values(T.models)];
const METRICS = { completionL35: (r) => r === null, redL35: (r) => r === 'redlight', departureL35: (r) => r === 'departure' || r === 'offroad', stallL35: (r) => r === 'stall' };
let t = 2027; const R = () => { t = (Math.imul(t, 1103515245) + 12345) >>> 0; return t / 4294967296; };
const toRun = (m, f) => ({ outcomes: Object.fromEntries([3, 5].map((lv) => [lv, m.levels[lv].reasonsByRoad.map((x) => (f(x) ? 1 : 0))])) });
const draw = (n, f) => Array.from({ length: n }, () => toRun(pool[Math.floor(R() * pool.length)], f));
// 효과 주입: 성공(1)을 늘리는 방향(완주) 또는 실패율을 줄이는 방향(위반·이탈·정체)은 '1 → 0' 으로 δ만큼
function inject(runs, delta, increase) {
  return runs.map((r) => ({ outcomes: Object.fromEntries(Object.entries(r.outcomes).map(([lv, o]) => { const p = o.reduce((a, b) => a + b, 0) / o.length; const q = increase ? delta / Math.max(1e-6, 1 - p) : delta / Math.max(1e-6, p); return [lv, o.map((v) => (increase ? (v === 0 && R() < q ? 1 : v) : (v === 1 && R() < q ? 0 : v)))]; })) }));
}
const SIMS = 120, REPS = 600, NS = [6, 8, 10, 12, 16], DELTAS = { completionL35: [0.05, 0.08, 0.1, 0.15], redL35: [0.03, 0.05, 0.08], departureL35: [0.05, 0.08, 0.1, 0.15], stallL35: [0.03, 0.05, 0.08] };
const out = { pool: pool.length, poolNote: 'P13 대조 M 6 + 처리 M+R1 6 (같은 M 계열 절차)', sims: SIMS, bootReps: REPS, rates: {}, seedSD: {}, results: {} };
for (const [k, f] of Object.entries(METRICS)) {
  const per = pool.map((m) => [3, 5].reduce((a, lv) => a + m.levels[lv].reasonsByRoad.filter(f).length, 0) / 100);
  const mu = per.reduce((a, b) => a + b, 0) / per.length; out.rates[k] = +mu.toFixed(4); out.seedSD[k] = +Math.sqrt(per.reduce((a, b) => a + (b - mu) ** 2, 0) / (per.length - 1)).toFixed(4);
  out.results[k] = {};
  for (const n of NS) {
    const hw = [], fp = []; const pw = Object.fromEntries(DELTAS[k].map((d) => [d, 0]));
    for (let s = 0; s < SIMS; s++) {
      const A = draw(n, f), B = draw(n, f), p0 = pairedRoadDiff(A, B, { reps: REPS, seed: 1 + s }).overall.seedAndRoadCI;
      hw.push((p0[1] - p0[0]) / 2); fp.push(p0[0] > 0 || p0[1] < 0 ? 1 : 0);
      for (const d of DELTAS[k]) { const inc = k === 'completionL35', A2 = inject(A, d, inc), ci = pairedRoadDiff(A2, B, { reps: REPS, seed: 1000 + s }).overall.seedAndRoadCI; if (inc ? ci[0] > 0 : ci[1] < 0) pw[d]++; }
    }
    hw.sort((a, b) => a - b);
    out.results[k][n] = { ciHalfWidthMedian: +hw[Math.floor(hw.length / 2)].toFixed(4), ciHalfWidthP90: +hw[Math.floor(0.9 * (hw.length - 1))].toFixed(4), falsePositiveRate: +(fp.reduce((a, b) => a + b, 0) / SIMS).toFixed(3), power: Object.fromEntries(Object.entries(pw).map(([d, c]) => [d, +(c / SIMS).toFixed(3)])) };
    console.log(k, n, JSON.stringify(out.results[k][n]));
  }
}
// 평균 속도(시드 단위): 같은 표본에서 시드 간 표준편차 → 비열등 마진 판단용
const sp = pool.map((m) => (m.levels[3].summary.avgSpeedKmh + m.levels[5].summary.avgSpeedKmh) / 2), spm = sp.reduce((a, b) => a + b, 0) / sp.length;
out.speed = { meanKmh: +spm.toFixed(2), seedSDKmh: +Math.sqrt(sp.reduce((a, b) => a + (b - spm) ** 2, 0) / (sp.length - 1)).toFixed(3) };
fs.mkdirSync('reports/oss_upgrade/data', { recursive: true }); fs.writeFileSync('reports/oss_upgrade/data/power.json', JSON.stringify(out, null, 1));
console.log(JSON.stringify({ rates: out.rates, seedSD: out.seedSD, speed: out.speed }));
