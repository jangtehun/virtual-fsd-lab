const { chromium, devices } = require('playwright'); const path = require('path');
(async () => {
  const b = await chromium.launch(); const ctx = await b.newContext({ ...devices['iPhone 13'], deviceScaleFactor: 2 }); const page = await ctx.newPage();
  const errs = []; page.on('pageerror', e => errs.push(String(e)));
  await page.goto('file://' + path.resolve(__dirname, '../index.html') + '?seed=5'); await page.waitForTimeout(400);
  await page.click('#btnCam'); // keep wide view for the screenshot
  const info = await page.evaluate(() => { __emergent.pause(true); const s = __emergent.sim; for (let t = 0; t < 5200; t++) s.step(); return { tick: s.tick, store: +s.store.toFixed(1), dep: s.stats.deposits, wd: s.stats.withdraws, acc: s.stats.accusations, pun: s.stats.punishments, season: s.season() }; });
  await page.waitForTimeout(1200);
  await page.screenshot({ path: path.join(__dirname, 'results', 'store-iphone13.png'), fullPage: true });
  console.log(JSON.stringify({ info, errs }));
  await b.close();
})();
