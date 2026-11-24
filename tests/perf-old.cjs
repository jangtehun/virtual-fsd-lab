// 최적화 전 빌드(계측기 없음) 측정: world.time 증가량과 rAF 횟수로 배속/FPS 계산
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
(async () => {
  require('fs').rmSync(SP + '/oldprofile', { recursive: true, force: true });
  const ctx = await chromium.launchPersistentContext(SP + '/oldprofile', { viewport: { width: 1600, height: 1000 }, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = ctx.pages()[0];
  await page.goto(process.argv[2]); await page.waitForFunction(() => window.lab); await page.waitForTimeout(4000);
  const mode = process.argv[3] || 'auto';
  await page.evaluate((m) => { lab.restartWorld(7); lab.timeScale = 8; lab.setMode(m); window.__f = 0; const c = () => { window.__f++; requestAnimationFrame(c); }; requestAnimationFrame(c); }, mode);
  await page.waitForTimeout(3000);
  const a = await page.evaluate(() => [lab.world.time, window.__f, performance.now()]);
  await page.waitForTimeout(20000);
  const b = await page.evaluate(() => [lab.world.time, window.__f, performance.now()]);
  const w = (b[2] - a[2]) / 1000;
  console.log(mode, 'simSpeed', ((b[0] - a[0]) / w).toFixed(2), 'rAF/s', ((b[1] - a[1]) / w).toFixed(1));
  await ctx.close();
})();
