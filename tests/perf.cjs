// 성능 측정: 12대 NPC, 목표 8배속. 사용: node tests/perf.cjs <label>
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const label = process.argv[2] || 'run';
(async () => {
  require('fs').rmSync(SP + '/perfprofile', { recursive: true, force: true });
  const ctx = await chromium.launchPersistentContext(SP + '/perfprofile', { viewport: { width: 1600, height: 1000 }, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = ctx.pages()[0]; const errs = [];
  page.on('pageerror', e => errs.push(e.message)); page.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
  await page.goto('http://localhost:5173/');
  await page.waitForFunction(() => window.lab, null, { timeout: 60000 }); await page.waitForTimeout(4000);
  const ev = (f, a) => page.evaluate(f, a);
  const out = { label, npc: await ev(() => lab.world.cars.length - 1) };
  const measure = async (mode, secs = 20) => {
    await ev((m) => { lab.restartWorld(7); lab.timeScale = 8; lab.setMode(m); }, mode);
    await page.waitForTimeout(3000);
    await ev(() => lab.prof.reset(lab.world.time));
    await page.waitForTimeout(secs * 1000);
    return ev(() => ({ ...lab.prof.report(lab.world.time), drawCalls: lab.view.renderer.info.render.calls }));
  };
  if (process.env.ONLY) { out[process.env.ONLY] = await measure(process.env.ONLY); console.log(JSON.stringify(out[process.env.ONLY].simSpeed), out[process.env.ONLY].fps); await ctx.close(); return; }
  out.expert = await measure('expert');
  out.collect = await measure('collect');
  out.auto = await measure('auto');
  // 학습 처리량: 합성 데이터 1024프레임, 시뮬레이션은 1배속 전문가 주행 유지
  await ev(() => {
    lab.setMode('expert'); lab.timeScale = 1;
    const img = new Uint8Array(lab.aiDS.imgSize), vec = new Float32Array(lab.aiDS.vecDim);
    for (let i = 0; i < 1024; i++) { for (let k = 0; k < img.length; k += 97) img[k] = (i * 7 + k) & 255; vec[0] = i / 1024; lab.aiDS.add(img, vec, [Math.sin(i), 0.3, 0.1], 1, 0); }
  });
  await ev(() => lab.prof.reset(lab.world.time));
  const t = await ev(async () => { const t0 = performance.now(); await lab.trainAI(1); return { sec: (performance.now() - t0) / 1000, batches: Math.floor(lab.aiDS.splitIndices().train.length / 32) }; });
  out.train = { ...t, batchesPerSec: +(t.batches / t.sec).toFixed(2), duringTrain: await ev(() => lab.prof.report(lab.world.time)) };
  out.errors = errs.slice(0, 5);
  console.log(JSON.stringify(out, null, 1));
  require('fs').writeFileSync(SP + `/perf-${label}.json`, JSON.stringify(out, null, 1));
  await ctx.close();
})();
