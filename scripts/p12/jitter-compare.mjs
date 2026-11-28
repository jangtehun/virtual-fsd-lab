// P12 조향 편차: 정상 주행 vs 최종 제동 전 10초 vs 정차 중 — 같은 에피소드 짝 비교 (restart-analysis.json의 perEpisode만 읽음)
//  지표: |정책 조향 − 전문가 조향| > 0.2 비율 · 평균 |차이| · 결정 간 정책 조향 변화량(jitter) · 같은 값의 전문가
//  짝: 같은 모델·같은 에피소드 순서로 기록된 정상/제동 전 창 (정상 창이 없는 에피소드는 제외). 부호 순위 검정(정규 근사)
import fs from 'node:fs';
const J = JSON.parse(fs.readFileSync('experiments/oss/P12/restart-analysis.json', 'utf8')).jitter.perEpisode;
// perEpisode 배열은 같은 순서로 push되지만 창이 없으면 건너뛰므로, 모델별 순서만으로는 짝이 보장되지 않는다 → 짝 비교는 모델 단위 평균으로 한다
const by = (L) => { const o = {}; for (const x of L) (o[x.model] ||= []).push(x); return o; };
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const N = by(J.normal), P = by(J.preBrake), S = by(J.stopped);
const rows = Object.keys(N).filter((m) => P[m]).map((m) => ({ model: m, normalGap02: mean(N[m].map((x) => x.rateGap02)), preGap02: mean(P[m].map((x) => x.rateGap02)), normalJit: mean(N[m].map((x) => x.meanDeltaPolicy)), preJit: mean(P[m].map((x) => x.meanDeltaPolicy)), expertJitNormal: mean(N[m].map((x) => x.meanDeltaExpert)), stoppedGap02: S[m] ? mean(S[m].map((x) => x.rateGap02)) : null }));
function signedRank(d) { const nz = d.filter((x) => x !== 0).map((x) => ({ x, a: Math.abs(x) })).sort((p, q) => p.a - q.a); nz.forEach((v, i) => (v.r = i + 1)); const W = nz.filter((v) => v.x > 0).reduce((s, v) => s + v.r, 0), n = nz.length, mu = (n * (n + 1)) / 4, sd = Math.sqrt((n * (n + 1) * (2 * n + 1)) / 24); const z = (W - mu) / sd; const p = 2 * (1 - 0.5 * (1 + erf(Math.abs(z) / Math.SQRT2))); return { n, W, z: +z.toFixed(2), p: +p.toFixed(4), positive: nz.filter((v) => v.x > 0).length }; }
function erf(x) { const t = 1 / (1 + 0.3275911 * x); return 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); }
const out = { unit: '모델(12개) 평균 — 에피소드 단위 짝이 보장되지 않아 모델 단위로 짝지음', rows, gap02PreVsNormal: signedRank(rows.map((r) => r.preGap02 - r.normalGap02)), jitterPreVsNormal: signedRank(rows.map((r) => r.preJit - r.normalJit)),
  means: { normalGap02: mean(rows.map((r) => r.normalGap02)), preGap02: mean(rows.map((r) => r.preGap02)), normalJitPolicy: mean(rows.map((r) => r.normalJit)), preJitPolicy: mean(rows.map((r) => r.preJit)), normalJitExpert: mean(rows.map((r) => r.expertJitNormal)) } };
fs.writeFileSync('experiments/oss/P12/jitter-compare.json', JSON.stringify(out, null, 1)); console.log(JSON.stringify({ ...out, rows: undefined }, null, 1));
