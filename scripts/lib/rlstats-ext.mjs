// ============================================================================
//  P10 통계 보강 (rlstats.mjs는 그대로 두고 추가 기능만 별도 모듈로)
//   데이터 형식: runs = [{ id, seed, outcomes: { [level]: number[] } }]  — outcomes[level][r] = 평가 도로 r(같은 시드 = 같은 도로)의 점수(완주 0/1)
//   - pairedRoadDiff        : 같은 평가 도로에서의 짝지은 비교(그룹 평균의 도로별 차이) + 도로 재표집(레벨 층화) CI + 불일치 도로 부호 검정
//   - hierarchicalBootstrap : 1단계 학습 시드 재표집 → 2단계 평가 도로 재표집(레벨별, 모든 시드에 같은 도로 집합 적용 = 도로 상관 보존)
//   - levelIQM              : 레벨별 IQM(시드 단위 완주율의 25% 절사 평균) + 전체 IQM(시드×레벨 점수 평탄화, rliable 정의)
//   - seedRangeCheck / runCorrelation : 학습·평가 시드 범위 분리 확인, 학습 시드 간 도로별 결과 상관(독립성 점검)
// ============================================================================
import { mean, trimMean, percentile, rng as mkRng } from './rlstats.mjs';

const levelsOf = (runs) => Object.keys(runs[0].outcomes).map(Number).sort((a, b) => a - b);
export const runScore = (run, lv, idx = null) => { const o = run.outcomes[lv]; if (!idx) return mean(o); let s = 0; for (const i of idx) s += o[i]; return s / idx.length; };

// 레벨별 IQM과 전체 IQM. 시드 수가 4 미만이면 절사할 표본이 없어 평균과 같아진다(그대로 보고).
export function levelIQM(runs, idxByLevel = null) {
  const L = levelsOf(runs), per = {}, all = [];
  for (const lv of L) { const xs = runs.map((r) => runScore(r, lv, idxByLevel && idxByLevel[lv])); per[lv] = trimMean(xs); all.push(...xs); }
  return { perLevel: per, overall: trimMean(all), meanOverLevels: mean(L.map((lv) => mean(runs.map((r) => runScore(r, lv, idxByLevel && idxByLevel[lv]))))) };
}

// 계층 부트스트랩: stat(runsSample, idxByLevel) → 숫자 또는 {key: 숫자}
export function hierarchicalBootstrap(runs, stat, { reps = 5000, ci = 0.95, seed = 1, resampleRoads = true } = {}) {
  const R = mkRng(seed), L = levelsOf(runs), nR = runs.length, point = stat(runs, null), keys = typeof point === 'number' ? null : Object.keys(point), samples = keys ? Object.fromEntries(keys.map((k) => [k, []])) : [];
  for (let b = 0; b < reps; b++) {
    const rs = Array.from({ length: nR }, () => runs[Math.floor(R() * nR)]);
    const idx = resampleRoads ? Object.fromEntries(L.map((lv) => { const n = runs[0].outcomes[lv].length; return [lv, Array.from({ length: n }, () => Math.floor(R() * n))]; })) : null;
    const v = stat(rs, idx); if (keys) for (const k of keys) samples[k].push(v[k]); else samples.push(v);
  }
  const lo = ((1 - ci) / 2) * 100, hi = 100 - lo, iv = (xs) => [percentile(xs, lo), percentile(xs, hi)];
  return keys ? Object.fromEntries(keys.map((k) => [k, { point: point[k], ci: iv(samples[k]) }])) : { point, ci: iv(samples) };
}

// 두 그룹의 짝지은 비교: 도로별 (그룹 A 시드 평균 − 그룹 B 시드 평균), 레벨 층화 도로 재표집 CI
//  + 시드 계층까지 넣은 CI(두 그룹 시드를 각각 재표집, 도로는 공통 재표집)
export function pairedRoadDiff(A, B, { reps = 5000, ci = 0.95, seed = 1 } = {}) {
  const L = levelsOf(A), R = mkRng(seed), lo = ((1 - ci) / 2) * 100, hi = 100 - lo;
  const roadMean = (G, lv, i) => mean(G.map((r) => r.outcomes[lv][i]));
  const diff = {}, out = { perLevel: {}, overall: null };
  for (const lv of L) { const n = A[0].outcomes[lv].length; diff[lv] = Array.from({ length: n }, (_, i) => roadMean(A, lv, i) - roadMean(B, lv, i)); }
  const overallOf = (d) => mean(L.map((lv) => mean(d[lv])));
  // 도로만 재표집 (모델 고정 = 이 모델 집합의 차이에 대한 평가 도로 불확실성)
  const bootRoad = { overall: [], ...Object.fromEntries(L.map((lv) => [lv, []])) };
  // 시드 + 도로 재표집 (학습 시드 변동까지 포함)
  const bootHier = [];
  for (let b = 0; b < reps; b++) {
    const idx = Object.fromEntries(L.map((lv) => { const n = diff[lv].length; return [lv, Array.from({ length: n }, () => Math.floor(R() * n))]; }));
    const dl = Object.fromEntries(L.map((lv) => [lv, mean(idx[lv].map((i) => diff[lv][i]))]));
    for (const lv of L) bootRoad[lv].push(dl[lv]); bootRoad.overall.push(mean(L.map((lv) => dl[lv])));
    const As = A.map(() => A[Math.floor(R() * A.length)]), Bs = B.map(() => B[Math.floor(R() * B.length)]);
    bootHier.push(mean(L.map((lv) => mean(idx[lv].map((i) => roadMean(As, lv, i) - roadMean(Bs, lv, i))))));
  }
  for (const lv of L) {
    const d = diff[lv], aOnly = d.filter((x) => x > 0).length, bOnly = d.filter((x) => x < 0).length;
    out.perLevel[lv] = { meanDiff: mean(d), roadCI: [percentile(bootRoad[lv], lo), percentile(bootRoad[lv], hi)], roadsAbetter: aOnly, roadsBbetter: bOnly, roadsTied: d.length - aOnly - bOnly, signTestP: signTest(aOnly, bOnly) };
  }
  const aAll = L.reduce((s, lv) => s + out.perLevel[lv].roadsAbetter, 0), bAll = L.reduce((s, lv) => s + out.perLevel[lv].roadsBbetter, 0);
  out.overall = { meanDiff: overallOf(diff), roadCI: [percentile(bootRoad.overall, lo), percentile(bootRoad.overall, hi)], seedAndRoadCI: [percentile(bootHier, lo), percentile(bootHier, hi)], roadsAbetter: aAll, roadsBbetter: bAll, signTestP: signTest(aAll, bAll),
    // 부호 검정은 도로만 확률 변수로 본다(시드 변동 무시). 시드 수가 다르면(예: 6개 평균 vs 단일 0/1) 평균 쪽이 '우세 도로'를 얻기 쉬워 편향 → 보조 지표로만
    signTestValid: A.length === B.length, nA: A.length, nB: B.length };
  return out;
}

// 양측 정확 부호 검정 (불일치 도로 수 k, m)
export function signTest(k, m) {
  const n = k + m; if (!n) return 1;
  const lgam = (x) => { let s = 0; for (let i = 2; i <= x; i++) s += Math.log(i); return s; };
  const pmf = (i) => Math.exp(lgam(n) - lgam(i) - lgam(n - i) - n * Math.log(2)), lo = Math.min(k, m);
  let p = 0; for (let i = 0; i <= lo; i++) p += pmf(i);
  return Math.min(1, 2 * p);
}

// 학습·검증·모니터·평가 시드 범위 분리 확인 (구간 단위 — 실제 사용 시드 목록이 없을 때의 구조적 검사)
export function seedRangeCheck(ranges) {
  const ks = Object.keys(ranges), res = [];
  for (let i = 0; i < ks.length; i++) for (let j = i + 1; j < ks.length; j++) {
    const [a0, a1] = ranges[ks[i]], [b0, b1] = ranges[ks[j]], ov = Math.max(0, Math.min(a1, b1) - Math.max(a0, b0) + 1);
    res.push({ a: ks[i], b: ks[j], overlapSeeds: ov });
  }
  return res;
}

// 학습 시드 간 도로별 결과 상관: 각 레벨에서 두 런의 0/1 결과 피어슨 상관의 평균과,
// 레벨 안에서 도로 순서를 섞었을 때(독립 가정)의 귀무 분포 대비 위치. 높은 상관 = 같은 출발점·같은 도로 난이도 공유(독립 표본 아님).
export function runCorrelation(runs, { perms = 500, seed = 7 } = {}) {
  const L = levelsOf(runs), R = mkRng(seed);
  const corr = (x, y) => { const mx = mean(x), my = mean(y); let sxy = 0, sx = 0, sy = 0; for (let i = 0; i < x.length; i++) { sxy += (x[i] - mx) * (y[i] - my); sx += (x[i] - mx) ** 2; sy += (y[i] - my) ** 2; } return sx && sy ? sxy / Math.sqrt(sx * sy) : null; };
  const avgPair = (get) => { const v = []; for (let i = 0; i < runs.length; i++) for (let j = i + 1; j < runs.length; j++) for (const lv of L) { const c = corr(get(i, lv), get(j, lv)); if (c !== null) v.push(c); } return v.length ? mean(v) : null; };
  const obs = avgPair((i, lv) => runs[i].outcomes[lv]);
  const nul = [];
  for (let p = 0; p < perms; p++) {
    const sh = runs.map((r) => Object.fromEntries(L.map((lv) => { const a = r.outcomes[lv].slice(); for (let k = a.length - 1; k > 0; k--) { const q = Math.floor(R() * (k + 1)); [a[k], a[q]] = [a[q], a[k]]; } return [lv, a]; })));
    const v = avgPair((i, lv) => sh[i][lv]); if (v !== null) nul.push(v);
  }
  return { meanPairCorr: obs, nullMean: nul.length ? mean(nul) : null, nullP95: nul.length ? percentile(nul, 95) : null, pValue: nul.length && obs !== null ? (nul.filter((x) => x >= obs).length + 1) / (nul.length + 1) : null };
}
