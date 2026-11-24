// 브라우저 스모크 테스트: 페이지 로드, 오류 확인, 스크린샷
const { chromium } = require('playwright');
(async () => {
  const out = process.argv[2] || 'shot.png';
  const wait = Number(process.argv[3] || 6000);
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') errors.push(m.type() + ': ' + m.text()); });
  page.on('pageerror', (e) => errors.push('PAGEERROR: ' + e.message));
  await page.goto('http://localhost:5173/');
  await page.waitForTimeout(wait);
  const info = await page.evaluate(() => {
    const l = window.lab; if (!l) return 'no lab';
    return { mode: l.mode, t: l.world.time.toFixed(1), egoV: l.world.ego.v.toFixed(1), backend: window.lab && 1, log: l.log.map(x => x.msg).slice(0, 5), coll: l.metrics.collisions };
  });
  console.log(JSON.stringify(info, null, 1));
  console.log(errors.slice(0, 15).join('\n'));
  await page.screenshot({ path: out });
  await browser.close();
})();
