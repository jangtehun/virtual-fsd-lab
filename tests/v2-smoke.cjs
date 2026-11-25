// 브라우저 통합 확인 (새 파이프라인): 망원 카메라 렌더 → DART 복귀 수집 → 미래 조향 레이블 → 학습(최적 체크포인트) → AI 주행 → 히트맵
// 사용: PORT=5174 node tests/v2-smoke.cjs
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const PORT = process.env.PORT || 5174;
(async () => {
  const fs = require('fs'); fs.rmSync(`${SP}/profile-v2smoke`, { recursive: true, force: true });
  const ctx = await chromium.launchPersistentContext(`${SP}/profile-v2smoke`, { viewport: { width: 1400, height: 900 }, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = ctx.pages()[0] || await ctx.newPage();
  const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto(`http://localhost:${PORT}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  const ev = (f, a) => p.evaluate(f, a);
  // 1) 수집
  await ev(() => { lab.saliency.on = false; lab.timeScale = 8; lab.settings.collectTarget = 700; lab.setMode('collect'); });
  await p.waitForFunction(() => lab.aiDS.count >= 700, null, { timeout: 900000, polling: 1000 });
  const col = await ev(() => {
    lab.setMode('expert');
    const ds = lab.aiDS, n = ds.count; let fut = 0, w25 = 0, teleNZ = 0, teleDiff = 0;
    for (let i = 0; i < n; i++) {
      const [c, k] = ds._loc(i), ch = ds.chunks[c], y = ch.y.subarray(k * 12, k * 12 + 12);
      if (Math.abs(y[10] - y[0]) > 1e-6) fut++;
      if (ch.w[k] === 2.5) w25++;
    }
    const img = ds.getImage(n - 1), W = 64 * 64 * 3;
    for (let q = 0; q < 3072; q++) { if (img[W + q]) teleNZ++; }
    return { n, fut, w25, dart: lab.dartStats, teleNZ, teleSize: ds.teleSize, outDim: ds.outDim };
  });
  console.log('수집:', JSON.stringify(col));
  // 2) 학습 (3에포크, 처음부터)
  const tr = await ev(async () => {
    lab.settings.fromScratch = true;
    const e = await lab.trainAI(3, 'v2 smoke');
    const m = (await lab.listVersions('ai')).find((x) => x.version === lab.aiVersion);
    return { ok: !!e, inputs: lab.aiModel.inputs.length, out: lab.aiModel.outputs[0].shape[1], bestEpoch: m && m.bestEpoch, restoredFrom: m && m.restoredFrom, val: m && m.val };
  });
  console.log('학습:', JSON.stringify(tr));
  // 3) AI 주행 + 히트맵 + 망원 미리보기
  await ev(() => { lab.timeScale = 1; lab.saliency.on = true; lab.saliency.target = 'light'; lab.setMode('auto'); });
  await p.waitForTimeout(6000);
  const drive = await ev(() => {
    const c = document.getElementById('teleCanvas'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let nz = 0; for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 0) nz++;
    return { aiOut: lab.aiOut.length, fut: lab.aiOut.slice(10).map((v) => +v.toFixed(3)), steer: +lab.world.ego.controls.steer.toFixed(3),
      blendOk: Math.abs(lab.world.ego.controls.steer - (0.85 * lab.aiOut[0] + 0.15 * lab.aiOut[10])) < 1e-6, sal: lab.sal && lab.sal.label, telePix: nz, tensors: window.__tf ? window.__tf.memory().numTensors : null };
  });
  console.log('주행:', JSON.stringify(drive));
  await p.waitForTimeout(4000);
  console.log('텐서(4초 후):', await ev(() => window.__tf ? window.__tf.memory().numTensors : null));
  await (await p.$('#sensors .panel')).screenshot({ path: `${SP}/v2-campanel.png` });
  console.log('errors:', errs.length ? errs.slice(0, 5) : '없음');
  await ctx.close();
})().catch((e) => { console.error('실패:', e); process.exit(1); });
