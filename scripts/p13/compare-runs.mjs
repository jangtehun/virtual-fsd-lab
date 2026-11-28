// P13 Phase 1: 두 exp-preserve 출력 디렉터리 비교 (켬/끔 · 재현). 시간 필드(minutes·trainedAt)만 제외
//  node scripts/p13/compare-runs.mjs <dirA> <dirB> [--evalOnly]
import fs from 'node:fs';
import path from 'node:path';
const [A, B, flag] = process.argv.slice(2), files = ['results.json', 'failure-buffer-meta.json', 'config.json', 'model.json', 'replay-meta.json'];
const strip = (o) => JSON.parse(JSON.stringify(o, (k, v) => (k === 'minutes' || k === 'trainedAt' ? undefined : v)));
function firstDiff(a, b, p = '') { if (JSON.stringify(a) === JSON.stringify(b)) return null; if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return `${p}: ${JSON.stringify(a)?.slice(0, 80)} ≠ ${JSON.stringify(b)?.slice(0, 80)}`; for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) { const d = firstDiff(a[k], b[k], `${p}/${k}`); if (d) return d; } return `${p}: 구조 다름`; }
const out = { A, B, files: {} };
for (const f of files) {
  const pa = path.join(A, f), pb = path.join(B, f);
  if (!fs.existsSync(pa) && !fs.existsSync(pb)) continue;
  if (!fs.existsSync(pa) || !fs.existsSync(pb)) { out.files[f] = { identical: false, diff: '한쪽에만 있음' }; continue; }
  let a = strip(JSON.parse(fs.readFileSync(pa, 'utf8'))), b = strip(JSON.parse(fs.readFileSync(pb, 'utf8')));
  if (flag === '--evalOnly' && f === 'results.json') { a = { eval: a.eval, weightDelta: a.weightDelta, curve: a.curve }; b = { eval: b.eval, weightDelta: b.weightDelta, curve: b.curve }; }
  const d = firstDiff(a, b); out.files[f] = { identical: d === null, diff: d };
}
out.allIdentical = Object.values(out.files).every((x) => x.identical);
console.log(JSON.stringify(out, null, 1)); process.exit(out.allIdentical ? 0 : 1);
