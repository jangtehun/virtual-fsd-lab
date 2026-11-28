// 큰 감사 결과 JSON을 요약(.summary.json)과 접근별 gzip JSONL(.approaches.jsonl.gz)로 나눈다 (원본 삭제)
//  node scripts/p13/compact.mjs <controller-audit-*.json> ...
import fs from 'node:fs';
import zlib from 'node:zlib';
for (const f of process.argv.slice(2)) {
  const d = JSON.parse(fs.readFileSync(f, 'utf8')), base = f.replace(/\.json$/, '');
  fs.writeFileSync(`${base}.approaches.jsonl.gz`, zlib.gzipSync(d.approaches.map((a) => JSON.stringify(a)).join('\n')));
  const { approaches, ...summary } = d; summary.approachesFile = `${base}.approaches.jsonl.gz`;
  fs.writeFileSync(`${base}.summary.json`, JSON.stringify(summary, null, 1)); fs.rmSync(f);
  console.log(f, '→', `${base}.summary.json`, `${base}.approaches.jsonl.gz`, (fs.statSync(`${base}.approaches.jsonl.gz`).size / 1e6).toFixed(1) + 'MB');
}
