// Browser checks: errors, ticking, speeds, tap-select, save/restore, visibility, frame timing. Chromium + iPhone emulation.
const { chromium, devices } = require('playwright');
const path = require('path'); const fs = require('fs');
const url = 'file://' + path.resolve(__dirname, '../index.html');
const outDir = process.argv[2] || path.resolve(__dirname, 'results');
fs.mkdirSync(outDir, { recursive: true });
(async () => {
  const browser = await chromium.launch();
  const res = {};
  for (const [name, opts] of [['iphone13', devices['iPhone 13']], ['desktop', { viewport: { width: 1400, height: 900 }, deviceScaleFactor: 1 }]]) {
    const ctx = await browser.newContext(opts); const page = await ctx.newPage();
    const errors = []; page.on('pageerror', e => errors.push(String(e))); page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    await page.goto(url + '?seed=20261212'); await page.waitForTimeout(1500);
    const r = { errors };
    r.tick1 = await page.evaluate(() => __emergent.sim.tick);
    // 20x throughput & frame timing
    await page.click('#speedSeg [data-speed="20"]');
    const perf = await page.evaluate(() => new Promise(res => { const t0 = performance.now(), k0 = __emergent.sim.tick; let n = 0, worst = 0, last = t0;
      function f(t) { n++; worst = Math.max(worst, t - last); last = t; if (t - t0 < 5000) requestAnimationFrame(f); else res({ fps: n / ((t - t0) / 1000), worstFrameMs: worst, ticksPerSec: (__emergent.sim.tick - k0) / ((t - t0) / 1000) }); } requestAnimationFrame(f); }));
    r.perf20x = perf;
    await page.click('#btnCam'); await page.evaluate(() => { __emergent.cam.active = false; __emergent.cam.settling = false; });
    // tap-select: tap on screen position of an agent
    const pos = await page.evaluate(() => { const s = __emergent.sim, a = s.agents[0], v = __emergent.view; __emergent.pause(true);
      const cv = document.getElementById('cv').getBoundingClientRect(); const sc = Math.min(v.cw, v.ch) / 64 * v.zoom;
      return { id: a.id, x: cv.left + (a.x - v.cx) * sc + v.cw / 2, y: cv.top + (a.y - v.cy) * sc + v.ch / 2 }; });
    if (name === 'iphone13') await page.touchscreen.tap(pos.x, pos.y); else await page.mouse.click(pos.x, pos.y);
    await page.waitForTimeout(500);
    r.selectedPanel = await page.evaluate(() => { const h = document.getElementById('apHead'); return h ? h.textContent.slice(0, 80) : null; });
    r.selectedOk = !!(r.selectedPanel && r.selectedPanel.includes('#' + pos.id));
    await page.screenshot({ path: path.join(outDir, `screen-${name}.png`), fullPage: name === 'iphone13' });
    // save → reload → restore
    const saved = await page.evaluate(() => { __emergent.trySave(__emergent.SAVE_KEY); return { tick: __emergent.sim.tick, hash: __emergent.sim.stateHash(), size: localStorage.getItem(__emergent.SAVE_KEY).length }; });
    await page.reload(); await page.waitForTimeout(300);
    const restored = await page.evaluate(() => { __emergent.pause(true); __emergent.tryLoad(__emergent.SAVE_KEY); return { tick: __emergent.sim.tick, hash: __emergent.sim.stateHash() }; });
    r.saveRestore = { saved, restored, ok: saved.hash === restored.hash };
    // visibility: hide event must autosave; then a 3 s main-thread stall (what a frozen/backgrounded tab looks like on resume)
    // must not trigger a catch-up burst (dt is clamped to 0.25 s and per-frame sim work to ~12 ms).
    const vis = await page.evaluate(() => new Promise(res => { __emergent.pause(false); __emergent.setSpeed(20); localStorage.removeItem(__emergent.AUTO_KEY);
      Object.defineProperty(document, 'hidden', { configurable: true, get: () => true }); document.dispatchEvent(new Event('visibilitychange'));
      const auto = !!localStorage.getItem(__emergent.AUTO_KEY);
      Object.defineProperty(document, 'hidden', { configurable: true, get: () => false }); document.dispatchEvent(new Event('visibilitychange'));
      requestAnimationFrame(() => { const k0 = __emergent.sim.tick; const t = performance.now(); while (performance.now() - t < 3000) {}
        requestAnimationFrame(() => { const jump = __emergent.sim.tick - k0; setTimeout(() => res({ autoSavedOnHide: auto, ticksAfter3sStall: jump, naiveCatchUpWouldBe: 600 }), 50); }); }); }));
    r.visibility = vis;
    r.errorsCount = errors.length;
    res[name] = r;
    await ctx.close();
  }
  await browser.close();
  console.log(JSON.stringify(res, null, 1));
  fs.writeFileSync(path.join(outDir, 'browser.json'), JSON.stringify(res, null, 1));
})();
