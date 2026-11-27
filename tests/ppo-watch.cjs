// V3 PPO 브라우저 관전·평가 점검: 기본 엔진 PPO → 챔피언 L1 관전 자동 시작 → 8배속 → L3 관전(도시) → 브라우저 평가(시드 2개) → 다른 엔진 복귀
// 사용: PORT=5176 node tests/ppo-watch.cjs
const { chromium } = require('playwright');
const SP = process.env.SP || '/tmp';
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1300, height: 850 } });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto(`http://localhost:${process.env.PORT || 5176}/`);
  await p.waitForFunction(() => window.lab && lab.mode === 'ppowatch' && lab.ppoWatch, null, { timeout: 120000 });
  await p.evaluate(() => { lab.timeScale = 8; });
  await p.waitForTimeout(8000);
  await p.screenshot({ path: `${SP}/ppo-l1.png` });
  const l1 = await p.evaluate(() => ({ engine: lab.engine, mode: lab.mode, track: !!lab.view.trackGroup, cityHidden: lab.view.cityStatic.every((o) => !o.visible), t: lab.ppoWatch.env.t.toFixed(1), dist: lab.ppoWatch.env.stats.dist.toFixed(0), badge: document.getElementById('driverBadge').textContent, tab: document.querySelector('#tabs button.on').dataset.tab, info: document.getElementById('ppoInfo').innerText.slice(0, 300) }));
  await p.click('#toolbar button[data-ppo="3"]');
  await p.waitForFunction(() => lab.ppoWatch && lab.ppoWatch.level === 3, null, { timeout: 30000 });
  await p.evaluate(() => { lab.timeScale = 4; });
  await p.waitForTimeout(8000);
  await p.screenshot({ path: `${SP}/ppo-l3.png` });
  const l3 = await p.evaluate(() => ({ cityShown: lab.view.cityStatic.every((o) => o.visible), track: !!lab.view.trackGroup, t: lab.ppoWatch.env.t.toFixed(1), runs: lab.ppoWatch.tally.n, nav: !!lab.ppoWatch.env.nav }));
  const ev = await p.evaluate(async () => { const r = await lab.runPPOEval('champion', [1, 3], 2); return JSON.parse(JSON.stringify(r)); });
  await p.waitForTimeout(500);
  await p.screenshot({ path: `${SP}/ppo-tab.png` });
  await p.selectOption('#engineSel', 'evo');
  await p.waitForTimeout(1500);
  const back = await p.evaluate(() => ({ engine: lab.engine, mode: lab.mode, cityShown: lab.view.cityStatic.every((o) => o.visible), trackGroup: !!lab.view.trackGroup, ppoBtnHidden: getComputedStyle(document.getElementById('ppoButtons')).display === 'none' }));
  console.log(JSON.stringify({ l1, l3, ev: { L1: ev[1] && ev[1].ok + '/' + ev[1].n, L3: ev[3] && ev[3].ok + '/' + ev[3].n }, back }, null, 1), errs.length ? errs.slice(0, 5) : '오류 없음');
  await b.close();
})();
