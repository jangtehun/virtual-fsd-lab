// 자가진화 v2 브라우저 스모크: 대시보드·진화 시작/일시정지·평균 θ 관전·BC 동일 벤치마크(1시드)·엔진 전환
// 사용: PORT=5175 node tests/evo2-browser.cjs [챔피언 JSON 경로(선택)]
const { chromium } = require('playwright');
const fs = require('fs');
const PORT = process.env.PORT || 5175, SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
(async () => {
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto(`http://localhost:${PORT}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  log('초기', JSON.stringify(await p.evaluate(() => ({ engine: lab.engine, stage: lab.evo.stage, active: lab.evo.idx.length, tab: document.querySelector('#tabs button.on').dataset.tab }))));
  const file = process.argv[2];
  if (file) {
    await p.setInputFiles('#evoFile', file);
    await p.waitForTimeout(1500);
    log('챔피언 파일 불러옴', JSON.stringify(await p.evaluate(() => ({ stage: lab.evo.stage, champ: lab.evo.champion && lab.evo.champion.from }))));
  } else {
    await p.click('#toolbar button[data-evo="toggle"]');
    await p.waitForTimeout(25000);
    await p.click('#toolbar button[data-evo="toggle"]');
    const st = await p.evaluate(() => ({ gen: lab.evo.gen, paused: lab.evo.paused, last: lab.evo.lastGen && { best: lab.evo.lastGen.best, vm: lab.evo.lastGen.vm.dist, sec: lab.evo.lastGen.sec } }));
    log('브라우저 진화 25초', JSON.stringify(st));
    if (!st.gen) throw new Error('세대 진행 없음');
  }
  await p.click('#tabs button[data-tab="evo"]');
  await p.click('#evoWatchMean');
  await p.waitForTimeout(12000);
  log('평균 θ 관전', JSON.stringify(await p.evaluate(() => ({ mode: lab.mode, driver: lab.world.ego.driver, w: lab.evoWatch }))));
  await p.screenshot({ path: `${SP}/evo2-watch.png` });
  // BC 동일 벤치마크 1시드 (90초 · 8배속)
  const b = await p.evaluate(async () => { lab.timeScale = 8; lab.startEvoBenchmark('mean'); await new Promise((ok) => { const id = setInterval(() => { if (lab.mode !== 'bench') { clearInterval(id); ok(); } }, 500); }); const r = lab.lastBench; return { model: r.model, engine: r.engine, dist: Math.round(r.distance), col: r.collisions, off: r.offroads, lane: r.laneDepartures, red: r.redLights }; });
  log('BC 동일 벤치마크 1시드', JSON.stringify(b));
  await p.screenshot({ path: `${SP}/evo2-dashboard.png` });
  await p.selectOption('#engineSel', 'bc'); await p.waitForTimeout(500); await p.selectOption('#engineSel', 'evo');
  log('오류:', errs.length ? errs.slice(0, 5) : '없음');
  await browser.close();
  if (errs.length) process.exit(1);
})().catch((e) => { console.error('실패:', e); process.exit(1); });
