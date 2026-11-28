// P8 브라우저 성능: PPO 관전(L3) 중 FPS · 프레임당 시뮬 시간 · JS 힙 · TF 텐서 수 (CPU 스로틀 1× / 4×)
// 사용: PORT=5177 node tests/browser-perf.cjs [출력.json]
const { chromium, devices } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--enable-precise-memory-info'] });
  const out = {};
  for (const [name, ctxOpt, throttle] of [['desktop', { viewport: { width: 1300, height: 850 } }, 1], ['iphone15pro-emul-cpu4x', { ...devices['iPhone 15 Pro'] }, 4]]) {
    const ctx = await b.newContext(ctxOpt), p = await ctx.newPage(), errs = []; p.on('pageerror', (e) => errs.push(e.message));
    const cdp = await ctx.newCDPSession(p); await cdp.send('Emulation.setCPUThrottlingRate', { rate: throttle });
    await p.goto(`http://localhost:${process.env.PORT || 5177}/`);
    await p.waitForFunction(() => window.lab && lab.mode === 'ppowatch' && lab.ppoWatch, null, { timeout: 180000 });
    await p.evaluate(() => lab.startPPOWatch('champion', 3));
    await p.waitForTimeout(3000);
    const r = await p.evaluate(async () => {
      const W = lab.ppoWatch, f = W.step.bind(W); let stepMs = 0, calls = 0; W.step = (...a) => { const t = performance.now(); const r = f(...a); stepMs += performance.now() - t; calls++; return r; };
      const tens0 = window.__tf.memory().numTensors, heap0 = performance.memory ? performance.memory.usedJSHeapSize : 0, sim0 = W.env.t;
      let frames = 0; const t0 = performance.now(); await new Promise((res) => { const loop = () => { frames++; if (performance.now() - t0 < 10000) requestAnimationFrame(loop); else res(); }; requestAnimationFrame(loop); });
      const wall = (performance.now() - t0) / 1000;
      return { fps: frames / wall, simSpeed: (W.env.t - sim0 + (W.tally.n ? 0 : 0)) / wall, stepMsPerFrame: stepMs / Math.max(1, calls), tensorDelta: window.__tf.memory().numTensors - tens0, heapMB: (performance.memory ? performance.memory.usedJSHeapSize : 0) / 1e6, heapDeltaMB: ((performance.memory ? performance.memory.usedJSHeapSize : 0) - heap0) / 1e6 };
    });
    out[name] = { ...r, cpuThrottle: throttle, errors: errs.slice(0, 3) };
    console.log(name, JSON.stringify(out[name]));
    await ctx.close();
  }
  if (process.argv[2]) require('fs').writeFileSync(process.argv[2], JSON.stringify(out, null, 1));
  await b.close();
})();
