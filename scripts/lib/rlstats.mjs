// ============================================================================
//  신뢰성 있는 성능 비교 지표 (google-research/rliable(Apache-2.0)의 정의를 JS로 재구현, 코드 미복사)
//   입력 형식(rliable과 동일): scores[run][task] — run = 독립 학습 시드(또는 독립 평가 단위), task = 레벨/시나리오 유형
//   - iqm: 전체 점수를 정렬해 양끝 25%를 잘라낸 평균 (scipy.stats.trim_mean(proportiontocut=0.25, axis=None))
//   - stratifiedBootstrap: 태스크별로 런을 복원 추출 → 지표 분포 → 백분위 신뢰 구간 (rliable StratifiedBootstrap + 'percentile')
//   - probabilityOfImprovement: 태스크별 Mann–Whitney U/(n·m) (동점 0.5), 같은 배열이면 0.5 → 태스크 평균
//   - performanceProfile: τ마다 '점수 > τ'인 (런, 태스크) 비율 (rliable run_score_deviation)
//  브라우저/Pages 런타임에서는 쓰지 않는 오프라인 평가 도구.
// ============================================================================
export const flat = (S) => S.flat();
export const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
export function median(xs) { const s = [...xs].sort((a, b) => a - b), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; }
export function std(xs, ddof = 1) { const m = mean(xs); return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, xs.length - ddof)); }
export function trimMean(xs, cut = 0.25) { const s = [...xs].sort((a, b) => a - b), n = s.length, lo = Math.floor(cut * n), hi = n - lo; return mean(s.slice(lo, hi)); }
// rliable과 같은 정의: mean·median은 '태스크별 런 평균'의 평균·중앙값, iqm은 모든 (런, 태스크) 점수의 25% 절사 평균
export const taskMeans = (S) => S[0].map((_, j) => mean(S.map((r) => r[j])));
export const aggregate = {
  mean: (S) => mean(taskMeans(S)), median: (S) => median(taskMeans(S)), iqm: (S) => trimMean(flat(S), 0.25),
  worst: (S) => Math.min(...flat(S)), std: (S) => std(flat(S)),
};
// numpy.percentile 기본(linear) 보간
export function percentile(xs, q) { const s = [...xs].sort((a, b) => a - b), pos = (q / 100) * (s.length - 1), lo = Math.floor(pos), hi = Math.ceil(pos); return s[lo] + (s[hi] - s[lo]) * (pos - lo); }
// 재현 가능한 난수 (mulberry32)
export function rng(seed) { let t = seed >>> 0; return () => { t = (t + 0x6d2b79f5) >>> 0; let r = Math.imul(t ^ (t >>> 15), t | 1); r ^= r + Math.imul(r ^ (r >>> 7), r | 61); return ((r ^ (r >>> 14)) >>> 0) / 4294967296; }; }
const resampleRuns = (S, R) => { const n = S.length, m = S[0].length, out = Array.from({ length: n }, () => new Array(m)); for (let j = 0; j < m; j++) for (let i = 0; i < n; i++) out[i][j] = S[Math.floor(R() * n)][j]; return out; };
export function stratifiedBootstrapCI(S, fn, { reps = 20000, ci = 0.95, seed = 1 } = {}) {
  const R = rng(seed), vals = new Float64Array(reps);
  for (let k = 0; k < reps; k++) vals[k] = fn(resampleRuns(S, R));
  const a = ((1 - ci) / 2) * 100; return { point: fn(S), lo: percentile(vals, a), hi: percentile(vals, 100 - a) };
}
export function probabilityOfImprovement(X, Y) {
  const m = X[0].length, ps = [];
  for (let j = 0; j < m; j++) {
    const xs = X.map((r) => r[j]), ys = Y.map((r) => r[j]);
    if (xs.length === ys.length && xs.every((v, i) => v === ys[i])) { ps.push(0.5); continue; }
    let u = 0; for (const x of xs) for (const y of ys) u += x > y ? 1 : x === y ? 0.5 : 0;
    ps.push(u / (xs.length * ys.length));
  }
  return mean(ps);
}
export function poiCI(X, Y, { reps = 20000, ci = 0.95, seed = 1 } = {}) {
  const R = rng(seed), vals = new Float64Array(reps);
  for (let k = 0; k < reps; k++) vals[k] = probabilityOfImprovement(resampleRuns(X, R), resampleRuns(Y, R));
  const a = ((1 - ci) / 2) * 100; return { point: probabilityOfImprovement(X, Y), lo: percentile(vals, a), hi: percentile(vals, 100 - a) };
}
export function performanceProfile(S, taus) { const f = flat(S); return taus.map((t) => f.filter((v) => v > t).length / f.length); }
// 에피소드 성공/실패(0/1) 목록 → 평가 단위(블록)별 성공률 행렬 (학습 시드가 1개뿐인 모델 비교용)
export function blockScores(episodesByTask, blocks) {
  const tasks = Object.keys(episodesByTask), S = Array.from({ length: blocks }, () => []);
  for (const t of tasks) { const e = episodesByTask[t], per = Math.floor(e.length / blocks); for (let b = 0; b < blocks; b++) S[b].push(mean(e.slice(b * per, (b + 1) * per))); }
  return { S, tasks };
}
