// 3D 뷰포트 ON/OFF · 학습 중 자동 일시정지 · 모바일 안전장치 검증
const { chromium, devices } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const GL = ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'];
(async () => {
  const b = await chromium.launch({ args: GL });
  const errs = [];
  const open = async (opts) => {
    const ctx = await b.newContext(opts);
    const p = await ctx.newPage();
    p.on('pageerror', (e) => errs.push('PAGEERROR ' + e.message));
    p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
    await p.goto('http://localhost:5173/');
    await p.waitForFunction(() => window.lab && lab.world.time > 0.5, null, { timeout: 60000 }).catch(() => console.log('대기 초과', errs));
    await p.waitForTimeout(3000);
    return { ctx, p, ev: (f, a) => p.evaluate(f, a) };
  };

  // ---------------- 데스크톱
  const { ctx, p, ev } = await open({ viewport: { width: 1600, height: 1000 } });
  console.log('WEBGL_PACK =', await ev(() => window.__tf.env().get('WEBGL_PACK')), '/ 모바일 한도 미적용:', await ev(() => lab.world.cars.length - 1), 'NPC');
  const measure = (mode, secs) => ev(async ([m, s]) => {
    lab.restartWorld(7); lab.timeScale = 8; lab.setMode(m);
    await new Promise((r) => setTimeout(r, 3000));
    lab.prof.reset(lab.world.time);
    await new Promise((r) => setTimeout(r, s * 1000));
    const r = lab.prof.report(lab.world.time);
    return { speed: +r.simSpeed.toFixed(2), fps: +r.fps.toFixed(1), renderMs: +(r.msPerSec.render || 0).toFixed(1) };
  }, [mode, secs]);
  const on = { expert: await measure('expert', 15), auto: await measure('auto', 15) };
  await p.click('#viewToggle');
  await p.waitForTimeout(500);
  const st = await ev(() => ({
    btn: document.getElementById('viewToggle').textContent,
    canvas: getComputedStyle(lab.view.renderer.domElement).display,
    overlay: document.getElementById('viewOff').innerText.replace(/\n/g, ' / '),
    radarLabelsVisible: [...document.querySelectorAll('.rlabel')].filter((d) => d.style.display !== 'none').length,
  }));
  console.log('OFF 상태:', st);
  // 센서 카메라가 계속 갱신되는지: 이미지 해시 변화
  const camChanges = await ev(async () => {
    lab.setMode('collect'); lab.timeScale = 2;
    const h = () => { let x = 0; const im = lab.lastObs.image; for (let i = 0; i < im.length; i += 7) x = (x * 31 + im[i]) | 0; return x; };
    const seen = new Set(); const f0 = lab.aiDS.count;
    for (let i = 0; i < 20; i++) { seen.add(h()); await new Promise((r) => setTimeout(r, 150)); }
    lab.setMode('expert');
    return { distinctFrames: seen.size, collected: lab.aiDS.count - f0 };
  });
  console.log('OFF 중 AI 카메라 갱신:', camChanges);
  const off = { expert: await measure('expert', 15), auto: await measure('auto', 15) };
  console.log('뷰포트 ON :', JSON.stringify(on));
  console.log('뷰포트 OFF:', JSON.stringify(off));
  await p.screenshot({ path: SP + '/viewport-off.png' });
  await p.click('#viewToggle');
  await p.waitForTimeout(800);
  console.log('다시 ON:', await ev(() => ({ btn: document.getElementById('viewToggle').textContent, canvas: getComputedStyle(lab.view.renderer.domElement).display, w: lab.view.renderer.domElement.width })));

  // 학습 중 자동 일시정지 → 원래 상태 복구
  const tr = await ev(async () => {
    lab.setMode('expert'); lab.timeScale = 1; lab.paused = false;
    const img = new Uint8Array(lab.aiDS.imgSize), vec = new Float32Array(lab.aiDS.vecDim);
    while (lab.aiDS.count < 400) lab.aiDS.add(img, vec, [0, 0.3, 0, 0, 0, 0, 1, 0, 0, 0], 1, 0);
    const p0 = lab.paused, t0 = lab.world.time;
    const pr = lab.trainAI(1);
    await new Promise((r) => setTimeout(r, 1500));
    const during = { paused: lab.paused, simAdvanced: +(lab.world.time - t0).toFixed(3), badge: document.getElementById('busyBadge').textContent };
    await pr;
    return { before: p0, during, after: lab.paused };
  });
  console.log('학습 중 일시정지:', JSON.stringify(tr));
  const tr2 = await ev(async () => { lab.paused = true; await lab.trainNPC(1).catch(() => {}); return lab.paused; });
  console.log('원래 일시정지 상태였으면 학습 후에도 일시정지 유지:', tr2);
  await ctx.close();

  // ---------------- 모바일 (iPhone 13 에뮬레이션)
  const m = await open({ ...devices['iPhone 13'] });
  console.log('모바일:', await m.ev(async () => {
    const { CONFIG } = await import('/src/config.js');
    return { pack: window.__tf.env().get('WEBGL_PACK'), overflow: document.documentElement.scrollWidth - innerWidth, touch: navigator.maxTouchPoints, width: innerWidth, datasetMax: CONFIG.data.datasetMax, batch: CONFIG.train.batchSize, npc: lab.world.cars.length - 1, dsCap: lab.aiDS.cap, toast: lab.log.length >= 0 && document.getElementById('toast').innerText.split('\n').find((t) => /모바일/.test(t)) };
  }));
  await m.p.waitForTimeout(4000);
  console.log('모바일 시뮬레이션 진행:', await m.ev(() => lab.world.time.toFixed(1) + 's'));
  await m.p.screenshot({ path: SP + '/mobile.png' });
  await m.ctx.close();

  console.log('errors:', errs.length ? errs.slice(0, 8) : '없음');
  await b.close();
})();
