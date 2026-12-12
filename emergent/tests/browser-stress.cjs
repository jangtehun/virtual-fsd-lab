// Mobile stress proxy: iPhone 13 emulation + 4x CPU throttling (Chromium CDP). Not real Safari.
const { chromium, devices } = require('playwright'); const path = require('path'); const fs = require('fs');
(async () => {
  const b = await chromium.launch(); const ctx = await b.newContext(devices['iPhone 13']); const page = await ctx.newPage();
  const cdp = await ctx.newCDPSession(page); await cdp.send('Emulation.setCPUThrottlingRate', { rate: 4 });
  await page.goto('file://' + path.resolve(__dirname, '../index.html') + '?seed=7'); await page.waitForTimeout(1000);
  const out = {};
  for (const [label, n] of [['40 agents', 40], ['160 agents', 160]]) {
    out[label] = await page.evaluate((n) => new Promise(res => {
      const E = window.Emergent; const s = __emergent.sim;
      // replace world in place with n agents (same API the UI uses)
      const ns = E.createSim(7, { nAgents: n, popCap: Math.max(160, n) }); Object.assign(s, ns); Object.setPrototypeOf(s, Object.getPrototypeOf(ns));
      __emergent.setSpeed(20); __emergent.pause(false);
      setTimeout(() => { const t0 = performance.now(), k0 = s.tick; let f = 0, worst = 0, last = t0;
        (function loop(t) { f++; worst = Math.max(worst, t - last); last = t; if (t - t0 < 6000) requestAnimationFrame(loop); else res({ pop: s.agents.length, fps: +(f / ((t - t0) / 1000)).toFixed(1), worstFrameMs: +worst.toFixed(1), ticksPerSec: +((s.tick - k0) / ((t - t0) / 1000)).toFixed(1), target: 200 }); })(t0); }, 1000);
    }), n);
  }
  console.log(JSON.stringify(out, null, 1)); fs.writeFileSync(path.join(__dirname, 'results', 'browser-stress.json'), JSON.stringify(out, null, 1)); await b.close();
})();
