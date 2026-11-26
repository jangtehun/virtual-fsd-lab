// 엔진 전환 회귀 검사: 기본 = 자가진화, BC 전환 시 기존 버튼·데이터 수집·자율주행이 그대로 동작, 다시 자가진화로 복귀
// 사용: PORT=5175 node tests/engine-switch.cjs
const { chromium } = require('playwright');
const PORT = process.env.PORT || 5175;
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
(async () => {
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await browser.newPage({ viewport: { width: 1400, height: 900 } });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto(`http://localhost:${PORT}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  const vis = (sel) => p.evaluate((s) => { const e = document.querySelector(s); return !!e && getComputedStyle(e).display !== 'none'; }, sel);
  const a0 = { engine: await p.evaluate(() => lab.engine), evoBtns: await vis('#evoButtons'), bcBtns: await vis('#bcButtons'), perc: await vis('#percPanel') };
  log('기본', JSON.stringify(a0));
  if (a0.engine !== 'evo' || !a0.evoBtns || a0.bcBtns || a0.perc) throw new Error('기본 엔진 UI 이상');
  await p.selectOption('#engineSel', 'bc');
  const a1 = { engine: await p.evaluate(() => lab.engine), evoBtns: await vis('#evoButtons'), bcBtns: await vis('#bcButtons'), perc: await vis('#percPanel'), tab: await p.evaluate(() => document.querySelector('#tabs button.on').dataset.tab) };
  log('BC 전환', JSON.stringify(a1));
  if (a1.engine !== 'bc' || a1.evoBtns || !a1.bcBtns || !a1.perc) throw new Error('BC UI 이상');
  await p.click('#toolbar button[data-act="collect"]');
  await p.waitForTimeout(8000);
  const c = await p.evaluate(() => ({ mode: lab.mode, frames: lab.aiDS.count }));
  log('수집', JSON.stringify(c));
  await p.click('#toolbar button[data-act="collect"]');
  await p.click('#toolbar button[data-act="auto"]');
  await p.waitForTimeout(6000);
  const au = await p.evaluate(() => ({ mode: lab.mode, driver: lab.world.ego.driver, t: lab.world.time.toFixed(1), out: lab.aiOut.slice(0, 3).map((x) => +x.toFixed(2)) }));
  log('자율주행', JSON.stringify(au));
  if (au.driver !== 'ai' || c.frames < 20) throw new Error('BC 동작 이상');
  await p.selectOption('#engineSel', 'evo');
  await p.waitForTimeout(1000);
  const back = { engine: await p.evaluate(() => lab.engine), mode: await p.evaluate(() => lab.mode), label: await p.evaluate(() => document.getElementById('sTrain').previousElementSibling.textContent) };
  log('복귀', JSON.stringify(back));
  if (back.mode !== 'expert' || back.label !== '세대 최고 Best') throw new Error('자가진화 복귀 이상');
  log('오류:', errs.length ? errs.slice(0, 5) : '없음');
  await browser.close();
  if (errs.length) process.exit(1);
})().catch((e) => { console.error('실패:', e); process.exit(1); });
