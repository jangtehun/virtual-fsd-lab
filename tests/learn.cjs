// 장시간 학습 검증 (영구 프로필 → IndexedDB 유지). 사용: node learn.cjs <collect N|trainai E|trainnpc E|bench|dagger SEC|state>
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
(async () => {
  const [cmd, arg] = process.argv.slice(2);
  const ctx = await chromium.launchPersistentContext(SP + '/profile', { viewport: { width: 1600, height: 1000 }, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = ctx.pages()[0] || await ctx.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push('PAGEERROR: ' + e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto('http://localhost:5173/');
  await page.waitForFunction(() => window.lab && lab.log.some(l => /백엔드|불러옴/.test(l.msg)) , null, { timeout: 60000 }).catch(() => {});
  await page.waitForTimeout(3000);
  const ev = (f, a) => page.evaluate(f, a);
  const t0 = Date.now();
  console.log('loaded:', await ev(() => ({ ai: lab.aiLabel, npc: lab.npcVersion, ds: lab.aiDS.count, npcds: lab.npcDS.count, log: lab.log.map(l => l.msg) })));
  if (cmd === 'collect') {
    await ev((n) => { lab.timeScale = 8; lab.settings.collectTarget = n; lab.setMode('collect'); }, Number(arg));
    await page.waitForFunction((n) => lab.aiDS.count >= n, Number(arg), { timeout: 3600000, polling: 2000 });
    await ev(() => lab.setMode('expert'));
    console.log(await ev(async () => { const a = await lab.aiDS.save(); const b = await lab.npcDS.save(); return [a, b, lab.aiDS.sourceCounts()]; }));
  } else if (cmd === 'trainnpc') {
    await ev((e) => lab.trainNPC(e), Number(arg));
  } else if (cmd === 'trainai') {
    await ev((e) => { lab.timeScale = 1; lab.paused = true; return lab.trainAI(e); }, Number(arg));
    console.log(await ev(() => lab.state.lossHistory.filter(h => h.model === 'ai').map(h => `v${h.version} ep${h.epoch} ${h.train.toFixed(4)}/${h.val.toFixed(4)}`)));
  } else if (cmd === 'bench') {
    await ev(() => { lab.timeScale = 4; lab.startBenchmark(); });
    await page.waitForFunction(() => lab.mode !== 'bench', null, { timeout: 3600000, polling: 2000 });
    console.log(await ev(() => lab.state.evalRecords.slice(-1)[0]));
    console.log(await ev(() => lab.incidents.slice(0, 8).map(i => i.typeLabel + ' | ' + i.analysis.advice.slice(0, 2).join(' / '))));
  } else if (cmd === 'dagger') {
    await ev(() => { lab.timeScale = 4; lab.setMode('dagger'); lab.daggerTime = 0; });
    await page.waitForFunction((s) => lab.daggerTime >= s && !lab.blocking, Number(arg), { timeout: 3600000, polling: 2000 });
    await ev(() => lab.setMode('expert'));
    console.log(await ev(() => ({ added: lab.daggerAdded, m: lab.metrics.summary(), src: lab.aiDS.sourceCounts(), inc: lab.incidents.length })));
    await ev(async () => { await lab.aiDS.save(); await lab.saveState(); });
  } else if (cmd === 'shot') {
    await ev((m) => { lab.timeScale = 1; lab.setMode(m || 'auto'); }, arg);
    await page.waitForTimeout(12000);
    await page.screenshot({ path: SP + '/shot-' + (arg || 'auto') + '.png' });
  }
  console.log('done in', ((Date.now() - t0) / 1000).toFixed(0), 's', errors.slice(0, 5));
  await ctx.close();
})();
