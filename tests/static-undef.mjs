// 정적 검사: 정의되지 않은 변수 참조(no-undef) — 계측·학습 스크립트처럼 실행해 보기 비싼 경로의 범위 오류를 실행 전에 잡는다
//  (P13 Phase 1: exp-preserve.mjs 계측 경로의 'auxF is not defined'를 계기로 추가)
//  node tests/static-undef.mjs
import { ESLint } from 'eslint';
import globals from 'globals';
import { execSync } from 'node:child_process';
const FILES = ['scripts/exp-preserve.mjs', 'scripts/lib/instrument.mjs', 'scripts/lib/yellowRule.mjs', 'scripts/lib/rlstats-ext.mjs', 'scripts/lib/evalSuite.mjs', 'src/rl/ppo.js', 'src/rl/env.js', 'src/agents/expert.js'];
const eslint = new ESLint({ overrideConfigFile: true, overrideConfig: { languageOptions: { ecmaVersion: 2024, sourceType: 'module', globals: { ...globals.node, ...globals.browser } }, rules: { 'no-undef': 'error' } } });
let fail = 0; const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };
for (const r of await eslint.lintFiles(FILES)) {
  const errs = r.messages.filter((m) => m.severity === 2);
  ok(errs.length === 0, `${r.filePath.replace(process.cwd() + '/', '')}: 정의되지 않은 참조 ${errs.length}건${errs.length ? ' — ' + errs.slice(0, 5).map((m) => `${m.line}:${m.message}`).join(' | ') : ''}`);
}
// 음성 대조: 수정 전 커밋(66a3deb)의 exp-preserve.mjs 에서 auxF 범위 오류가 검출돼야 한다
const old = execSync('git show 66a3deb:scripts/exp-preserve.mjs').toString(), [ro] = await eslint.lintText(old, { filePath: 'scripts/exp-preserve.mjs' });
const hit = ro.messages.filter((m) => m.severity === 2 && /auxF/.test(m.message));
ok(hit.length > 0, `음성 대조: 수정 전 exp-preserve.mjs 에서 'auxF' 미정의 참조 검출 (${hit.map((m) => m.line).join(',')}행)`);
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과'); process.exit(fail ? 1 : 0);
