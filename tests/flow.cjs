// 전체 흐름 테스트: 데이터 수집 → NPC 학습 → AI 학습 → 자율주행/DAgger/평가
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
(async () => {
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push('PAGEERROR: ' + e.message));
  await page.goto('http://localhost:5173/');
  await page.waitForFunction(() => window.lab && window.lab.log.length >= 0, null, { timeout: 30000 });
  await page.waitForTimeout(2000);
  const step = process.argv[2] || 'collect';
  const ev = (f) => page.evaluate(f);
  console.log('backend', await ev(() => (window.tf ? 1 : 0)));
  // 빠른 테스트용으로 수집 목표 축소
  await ev(() => { lab.timeScale = 8; lab.setMode('collect'); });
  const t0 = Date.now();
  await page.waitForFunction(() => lab.aiDS.count >= 600, null, { timeout: 300000, polling: 1000 });
  console.log('collected', await ev(() => [lab.aiDS.count, lab.npcDS.count, lab.world.time.toFixed(0)]), (Date.now() - t0) / 1000, 's');
  await page.screenshot({ path: SP + '/collect.png' });
  await ev(() => { lab.setMode('expert'); lab.timeScale = 1; });
  // NPC 학습 (에포크 축소)
  let t1 = Date.now();
  await ev(() => lab.trainNPC(5));
  console.log('npc trained', await ev(() => [lab.npcVersion, lab.npcCtl.active, JSON.stringify(lab.state.lossHistory.slice(-2))]), (Date.now() - t1) / 1000, 's');
  t1 = Date.now();
  await ev(() => lab.trainAI(2));
  console.log('ai trained', await ev(() => [lab.aiVersion, JSON.stringify(lab.state.lossHistory.filter(h => h.model === 'ai'))]), (Date.now() - t1) / 1000, 's');
  await ev(() => { lab.timeScale = 4; lab.setMode('dagger'); });
  await page.waitForTimeout(25000);
  console.log('dagger', await ev(() => ({ added: lab.daggerAdded, mode: lab.mode, inc: lab.incidents.length, m: lab.metrics.summary(), busy: lab.busy, log: lab.log.slice(0, 6).map(l => l.msg) })));
  await page.screenshot({ path: SP + '/dagger.png' });
  await ev(() => { document.querySelector('#tabs button[data-tab="feedback"]').click(); });
  await page.waitForTimeout(500);
  await page.screenshot({ path: SP + '/feedback.png' });
  console.log('ERRORS:', errors.slice(0, 10).join('\n'));
  await browser.close();
})();
