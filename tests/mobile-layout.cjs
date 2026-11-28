// 모바일 레이아웃 점검 (iPhone 15 Pro 에뮬레이션): 가로 넘침·오류 · 사용: node tests/mobile-layout.cjs <스크린샷 폴더>
const { chromium, devices } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const ctx = await b.newContext({ ...devices['iPhone 15 Pro'] });
  const p = await ctx.newPage(); const errs = []; p.on('pageerror', (e) => errs.push(e.message));
  await p.goto('http://localhost:5177/');
  await p.waitForFunction(() => window.lab && lab.mode === 'ppowatch' && lab.ppoWatch, null, { timeout: 120000 });
  await p.waitForTimeout(4000);
  await p.screenshot({ path: process.argv[2] + '/mob1.png' });
  await p.evaluate(() => document.getElementById('tab-ppo').scrollIntoView());
  await p.waitForTimeout(800);
  await p.screenshot({ path: process.argv[2] + '/mob2.png' });
  const ov = await p.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  console.log('가로 넘침', ov, errs.length ? errs : '오류 없음');
  await b.close();
})();
