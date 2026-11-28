// 센서 디버그 패널 점검: PPO 관전(L3) → 디버그 패널 열기 → 측정·정답 표시 확인
// 사용: PORT=5177 SP=<스크린샷 폴더> node tests/sensor-debug.cjs
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1300, height: 900 } });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message));
  await p.goto(`http://localhost:${process.env.PORT || 5177}/`);
  await p.waitForFunction(() => window.lab && lab.mode === 'ppowatch' && lab.ppoWatch, null, { timeout: 120000 });
  await p.click('#toolbar button[data-ppo="3"]');
  await p.waitForFunction(() => lab.ppoWatch && lab.ppoWatch.level === 3, null, { timeout: 30000 });
  await p.evaluate(() => { document.getElementById('ppoDbg').open = true; document.getElementById('ppoDbg').scrollIntoView(); });
  await p.waitForTimeout(4000);
  const r = await p.evaluate(() => ({ txt: document.getElementById('ppoDbgTxt').textContent, beams: lab.ppoWatch.debug().beams.length, refl: lab.ppoWatch.debug().refl.length }));
  const url = await p.evaluate(() => document.getElementById('ppoDbgCanvas').toDataURL()); require('fs').writeFileSync((process.env.SP || '/tmp') + '/sensor-debug.png', Buffer.from(url.split(',')[1], 'base64'));
  console.log(JSON.stringify(r), errs.length ? errs : '오류 없음');
  await b.close();
})();
