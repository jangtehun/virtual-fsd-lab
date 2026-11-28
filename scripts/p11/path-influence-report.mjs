// P11 경로별 정책 변화 기여도 보고 (분석 구조) — 계측 실행 디렉터리의 updates.jsonl만 읽는다. 학습·모델 갱신 없음.
//  node scripts/p11/path-influence-report.mjs <계측 디렉터리> [출력.json]
//  출력 스키마(경로별, experiments/oss/P11/aux-influence-schema.json 참조):
//   optimizer · lr · callsPerUpdate{mean,min,max} · gradNorm{mean,p90} · stepMoveRelPerCall · probeActionChangePerCall · probeKLPerCall
//   cumulative{share, netMoveRel} (마지막 업데이트 기준) · perUpdate[{u, steps, gradNorm, stepMoveRel, probeKL}]
//  PPO 경로에는 klAnchorMean·approxKLMean, 전체에는 klToRefOnProbe·totalRelChange 시계열.
import fs from 'node:fs';
import path from 'node:path';
const [dir, out] = process.argv.slice(2);
if (!dir) { console.error('사용법: node scripts/p11/path-influence-report.mjs <계측 디렉터리> [출력.json]'); process.exit(2); }
const lines = fs.readFileSync(path.join(dir, 'updates.jsonl'), 'utf8').trim().split('\n').filter(Boolean).map((l) => JSON.parse(l));
const q = (xs, p) => { const s = xs.filter((x) => x !== null && x !== undefined).sort((a, b) => a - b); return s.length ? s[Math.floor(p * (s.length - 1))] : null; };
const mean = (xs) => { const s = xs.filter((x) => x !== null && x !== undefined); return s.length ? s.reduce((a, b) => a + b, 0) / s.length : null; };
const paths = {};
for (const L of lines) for (const [p, w] of Object.entries(L.paths || {})) (paths[p] ||= []).push({ u: L.u, ...w });
const last = lines[lines.length - 1] || {};
const rep = { source: dir, updates: lines.length, measured: lines.length > 0, paths: {}, global: { klToRefOnProbe: lines.map((L) => [L.u, L.cumulative?.klToRefOnProbe ?? null]), totalRelChange: lines.map((L) => [L.u, L.cumulative?.totalRelChange ?? null]), probeAction: lines.map((L) => [L.u, L.probeAction || null]) } };
for (const [p, W] of Object.entries(paths)) {
  const steps = W.map((w) => w.steps), totSteps = steps.reduce((a, b) => a + b, 0);
  const probeSteps = W.reduce((a, w) => a + (w.probeSteps || 0), 0);
  rep.paths[p] = {
    optimizer: W[W.length - 1].optimizer ?? null, lr: W[W.length - 1].lr ?? null,
    callsPerUpdate: { mean: totSteps / lines.length, min: Math.min(...steps), max: Math.max(...steps) },
    gradNorm: { mean: mean(W.map((w) => w.meanGradNorm)), p90: q(W.map((w) => w.meanGradNorm), 0.9) },
    stepMoveRelPerCall: totSteps ? W.reduce((a, w) => a + w.stepMoveRel, 0) / totSteps : null,
    probeActionChangePerCall: probeSteps ? W.reduce((a, w) => a + (w.probeActionChangeSum || 0), 0) / probeSteps : null,
    probeKLPerCall: probeSteps ? W.reduce((a, w) => a + (w.probeKLStepSum || 0), 0) / probeSteps : null,
    ...(p === 'ppo_actor' ? { klAnchorMean: mean(W.map((w) => w.klAnchorMean)), approxKLMean: mean(W.map((w) => w.approxKLMean)) } : {}),
    cumulative: { share: last.cumulative?.share?.[p] ?? null, netMoveRel: last.cumulative?.netMoveRel?.[p] ?? null },
    perUpdate: W.map((w) => ({ u: w.u, steps: w.steps, gradNorm: w.meanGradNorm, stepMoveRel: w.stepMoveRel, probeKL: w.probeKLStepSum })),
  };
}
const o = out || path.join(dir, 'path-influence.json'); fs.writeFileSync(o, JSON.stringify(rep, null, 1));
console.log('| 경로 | 최적화기 | lr | 호출/업데이트 | 기울기 노름 | 호출당 이동(상대) | 호출당 탐침 변화 | 호출당 탐침 KL | 누적 기여 비율 |');
for (const [p, r] of Object.entries(rep.paths)) console.log(`| ${p} | ${r.optimizer ?? '-'} | ${r.lr ?? '-'} | ${r.callsPerUpdate.mean.toFixed(1)} | ${r.gradNorm.mean?.toFixed(3) ?? '-'} | ${r.stepMoveRelPerCall?.toExponential(2) ?? '-'} | ${r.probeActionChangePerCall?.toExponential(2) ?? '-'} | ${r.probeKLPerCall?.toExponential(2) ?? '-'} | ${r.cumulative.share?.toFixed(3) ?? '-'} |`);
