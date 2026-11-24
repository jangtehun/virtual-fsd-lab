// 모바일 성능 측정 (iPhone 13 에뮬레이션 + CPU 4배 감속, SwiftShader)
// 사용: node tests/mobile-perf.cjs <label> [cpu감속배수=4]
const { chromium, devices } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const label = process.argv[2] || 'mobile';
const rate = Number(process.argv[3] || 4);
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--enable-precise-memory-info'] });
  const ctx = await b.newContext({ ...devices['iPhone 13'] });
  const p = await ctx.newPage();
  const errs = [];
  p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  const cdp = await ctx.newCDPSession(p);
  await cdp.send('Emulation.setCPUThrottlingRate', { rate });
  await p.goto('http://localhost:5173/');
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  await p.waitForTimeout(3000);
  const out = { label, rate, npc: await p.evaluate(() => lab.world.cars.length - 1) };
  const measure = (mode, scale, secs) => p.evaluate(async ([m, sc, s]) => {
    lab.restartWorld(7); lab.timeScale = sc; lab.setMode(m);
    await new Promise((r) => setTimeout(r, 4000));
    lab.prof.reset(lab.world.time);
    const lt = []; const po = new PerformanceObserver((l) => { for (const e of l.getEntries()) lt.push(e.duration); });
    try { po.observe({ type: 'longtask', buffered: false }); } catch { /* 미지원 */ }
    await new Promise((r) => setTimeout(r, s * 1000));
    po.disconnect();
    const rep = lab.prof.report(lab.world.time);
    const ms = (k) => +((rep.msPerSec[k] || 0)).toFixed(0);
    return {
      speed: rep.simSpeed, fps: rep.fps, longTasks: lt.length, worstTaskMs: lt.length ? Math.round(Math.max(...lt)) : 0,
      msPerSec: { sim: ms('frameSim'), render: ms('render'), ui: ms('ui'), camera: ms('camera'), infer: ms('infer'), sal: ms('saliency') },
      heapMB: performance.memory ? +(performance.memory.usedJSHeapSize / 1e6).toFixed(0) : null,
      tfMB: +(window.__tf.memory().numBytes / 1e6).toFixed(1), tfTensors: window.__tf.memory().numTensors,
    };
  }, [mode, scale, secs]);
  out.expert = await measure('expert', 2, 15);
  out.collect = await measure('collect', 2, 15);
  out.auto = await measure('auto', 2, 15);
  // 학습 처리량 (합성 600프레임, 1에포크)
  out.train = await p.evaluate(async () => {
    lab.setMode('expert');
    const img = new Uint8Array(lab.aiDS.imgSize), vec = new Float32Array(lab.aiDS.vecDim);
    while (lab.aiDS.count < 600) { const i = lab.aiDS.count; for (let q = 0; q < img.length; q += 97) img[q] = (i * 7 + q) & 255; lab.aiDS.add(img, vec, [0, 0.3, 0, 0, 0, 0, 1, 0, 0, 0], 1, 0); }
    const t0 = performance.now(); await lab.trainAI(1);
    const n = Math.floor(lab.aiDS.splitIndices().train.length / (await import('/src/config.js')).CONFIG.train.batchSize);
    return { sec: +((performance.now() - t0) / 1000).toFixed(1), samplesPerSec: +((lab.aiDS.splitIndices().train.length) / ((performance.now() - t0) / 1000)).toFixed(0), tfMBAfter: +(window.__tf.memory().numBytes / 1e6).toFixed(1), batches: n };
  });
  out.errors = errs.slice(0, 5);
  console.log(JSON.stringify(out, null, 1));
  require('fs').writeFileSync(`${SP}/mobile-${label}.json`, JSON.stringify(out, null, 1));
  await b.close();
})();
