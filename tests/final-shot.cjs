const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
(async () => {
  const ctx = await chromium.launchPersistentContext(SP + '/profile', { viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = ctx.pages()[0]; const errs = [];
  page.on('pageerror', e => errs.push(e.message));
  await page.goto('http://localhost:5173/'); await page.waitForTimeout(6000);
  await page.evaluate(() => { lab.setMode('auto'); document.querySelector('#tabs button[data-tab="records"]').click(); });
  await page.waitForTimeout(15000);
  await page.screenshot({ path: SP + '/final-auto.png' });
  console.log(errs);
  await ctx.close();
})();
