// 1단계 코스 관전 점검: 버튼 → 코스 지오메트리로 전환 → 챔피언 주행(8배속) → 코스 결과 기록 → 다른 모드로 복귀 시 도시 복원
// 사용: PORT=5175 node tests/track-watch.cjs
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user-virtual-fsd-lab/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1300, height: 850 } });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto(`http://localhost:${process.env.PORT || 5175}/`); await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  await p.click('#evoTrack');
  await p.waitForFunction(() => lab.mode === 'evotrack' && lab.trackWatch && lab.trackWatch.ep, null, { timeout: 30000 });
  await p.evaluate(() => { lab.timeScale = 8; });
  await p.waitForTimeout(6000);
  await p.screenshot({ path: `${SP}/track-watch.png` });
  await p.waitForFunction(() => lab.trackWatch.runs.length >= 3, null, { timeout: 600000, polling: 1000 });
  const r = await p.evaluate(() => ({ mode: lab.mode, track: lab.world.network.isTrack, runs: lab.trackWatch.runs.map((x) => ({ c: x.course, d: Math.round(x.dist), e: +(x.laneErr * 100).toFixed(1), death: x.death })), cityHidden: lab.view.cityStatic.every((o) => !o.visible), badge: document.getElementById('driverBadge').textContent }));
  await p.click('#toolbar button[data-act="expert"]');
  await p.waitForTimeout(1500);
  const back = await p.evaluate(() => ({ mode: lab.mode, track: !!lab.world.network.isTrack, cityShown: lab.view.cityStatic.every((o) => o.visible), trackGroup: !!lab.view.trackGroup, t: lab.world.time.toFixed(1) }));
  console.log(JSON.stringify({ r, back }, null, 1), errs.length ? errs.slice(0, 3) : '오류 없음');
  await b.close();
})();
