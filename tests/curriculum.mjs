// 적응형 커리큘럼 단위 테스트 (가상 학습자): node tests/curriculum.mjs
import { AdaptiveCurriculum } from '../src/scenarios/curriculum.js';
let fail = 0; const ok = (c, m) => { console.log(`${c ? 'PASS' : 'FAIL'}  ${m}`); if (!c) fail++; };
// 가상 학습자: 유형별 실력 skill, 성공 확률 = 1/(1+exp(8(d − skill)))
const skill = { easy: 0.9, mid: 0.5, hard: 0.05 }, rng = (() => { let t = 3; return () => { t = (t * 1103515245 + 12345) % 2147483648; return t / 2147483648; }; })();
const C = new AdaptiveCurriculum({ types: ['easy', 'mid', 'hard'], seed: 5, retainFrac: 0.25, make: (type, seed, d) => ({ type, seed, d }) });
C.state.easy.d = C.state.mid.d = C.state.hard.d = 0.2;
let retain = 0, n = 0; const counts = { easy: 0, mid: 0, hard: 0 };
for (let i = 0; i < 4000; i++) {
  const task = C.next(); n++;
  if (task.kind === 'level') { retain++; if (!(task.seed >= 1 && task.seed <= 800000)) ok(false, '보존 과제 시드 범위'); continue; }
  counts[task.type]++;
  const d = C.state[task.type].d, p = 1 / (1 + Math.exp(8 * (d - skill[task.type])));
  C.report(task, rng() < p);
}
const S = C.summary();
console.log(JSON.stringify(S), JSON.stringify(counts));
ok(S.easy.d >= 0.7, `실력 높은 유형은 난이도 상승 (${S.easy.d})`);
ok(S.hard.d <= 0.1, `실력 낮은 유형은 난이도를 올리지 않고 낮춤 (${S.hard.d})`);
ok(S.mid.d > 0.2 && S.mid.d < 0.7, `중간 유형은 목표 성공률 대역 근처에서 유지 (${S.mid.d})`);
ok(counts.hard > counts.easy, `약한 유형을 더 자주 출제 (hard ${counts.hard} > easy ${counts.easy})`);
ok(Math.abs(retain / n - 0.25) < 0.03, `L1·L2 보존 과제 비율 ${(retain / n).toFixed(3)} ≈ 0.25`);
const A = new AdaptiveCurriculum({ seed: 9 }), B = new AdaptiveCurriculum({ seed: 9 });
ok(JSON.stringify([A.next(), A.next(), A.next()]) === JSON.stringify([B.next(), B.next(), B.next()]), '같은 시드 = 같은 과제 순서');
console.log(fail ? `\n${fail}개 실패` : '\n전부 통과'); process.exit(fail ? 1 : 0);
