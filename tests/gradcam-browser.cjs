// 브라우저 Grad-CAM 검증: 수집 → 학습 → AI 주행 중 히트맵 (제동/신호/조향) 캡처 + 사고 리포트 히트맵
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
(async () => {
  const ctx = await chromium.launchPersistentContext(SP + '/profile-gradcam', { viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 2, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = ctx.pages()[0] || await ctx.newPage();
  const errs = [];
  p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  const ev = (f, a) => p.evaluate(f, a);
  await p.goto('http://localhost:5173/');
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 60000 });
  await p.waitForTimeout(3000);
  const have = await ev(() => ({ ds: lab.aiDS.count, v: lab.aiVersion }));
  console.log('시작:', have);
  if (have.v === 0) {
    if (have.ds < 3000) {
      await ev(() => { lab.timeScale = 8; lab.settings.collectTarget = 3000; lab.setMode('collect'); });
      await p.waitForFunction(() => lab.aiDS.count >= 3000, null, { timeout: 1800000, polling: 2000 });
      await ev(() => lab.setMode('expert'));
    }
    const t0 = Date.now();
    await ev(() => lab.trainAI(4, 'Grad-CAM 검증'));
    console.log('학습:', ((Date.now() - t0) / 1000).toFixed(0) + 's', await ev(() => lab.state.lossHistory.filter((h) => h.model === 'ai').slice(-1).map((h) => `val ${h.val.toFixed(4)} 제어 ${h.valCtrl.toFixed(4)} 신호 ${(h.lightAcc * 100).toFixed(0)}% 차선MAE ${(h.laneMAE * 100).toFixed(0)}cm`)[0]));
  }
  // AI 주행: 히트맵 계산 주기/비용
  await ev(() => { lab.timeScale = 1; lab.setMode('auto'); lab.saliency.on = true; lab.saliency.target = 'auto'; });
  await p.waitForTimeout(4000);
  await ev(() => lab.prof.reset(lab.world.time));
  await p.waitForTimeout(8000);
  console.log('비용:', await ev(() => { const r = lab.prof.report(lab.world.time); return { salPerSec: +(r.calls.saliency / r.wallSec).toFixed(1), salMs: +(r.msPerSec.saliency * r.wallSec / r.calls.saliency).toFixed(1), inferMs: +(r.msPerSec.infer * r.wallSec / r.calls.infer).toFixed(1), tensors: window.__tf.memory().numTensors }; }));
  const cam = await p.$('#camCanvas');
  const shots = [];
  // 대상별 캡처: 제동 판단(정지/감속 중), 신호 인식(신호 앞), 조향(커브)
  for (const [target, cond, name] of [
    ['brake', () => lab.aiOut[2] > 0.25 && lab.world.ego.driver === 'ai', 'brake'],
    ['light', () => lab.perc && lab.perc[3] === 0 && (lab.perc[4] === 1 || lab.perc[6] === 1), 'light'],
    ['steer', () => Math.abs(lab.aiOut[0]) > 0.12 && lab.world.ego.v > 2, 'steer'],
  ]) {
    await ev((t) => { lab.saliency.target = t; lab._lastSal = 0; }, target);
    try {
      await p.waitForFunction(cond, null, { timeout: 120000, polling: 200 });
      await p.waitForTimeout(700);
      await cam.screenshot({ path: `${SP}/gradcam-${name}.png` });
      const info = await ev(() => ({ label: document.getElementById('salInfo').textContent, peak: (() => { const s = lab.sal; if (!s) return null; let k = 0; for (let i = 1; i < s.map.length; i++) if (s.map[i] > s.map[k]) k = i; return { row: Math.floor(k / s.w), col: k % s.w }; })() }));
      shots.push(name); console.log(`  [${name}]`, info);
    } catch { console.log(`  [${name}] 상황 대기 시간 초과`); }
  }
  // 사고 리포트의 결정적 순간 히트맵
  await ev(() => { lab.timeScale = 4; lab.setMode('auto'); });
  try {
    await p.waitForFunction(() => lab.incidents.some((i) => i.critCam), null, { timeout: 240000, polling: 500 });
    console.log('사고 히트맵:', await ev(() => lab.incidents.filter((i) => i.critCam).slice(0, 3).map((i) => `${i.typeLabel} / ${i.analysis.weakness} → ${i.critCam.label}`)));
    await ev(() => { lab.setMode('expert'); });
    await p.click('#tabs button[data-tab="feedback"]');
    await p.waitForTimeout(800);
    await (await p.$('#incidentList .inc')).screenshot({ path: `${SP}/gradcam-incident.png` });
  } catch { console.log('사고 대기 시간 초과'); }
  // 끄기 → 계산 중단
  await ev(() => { lab.saliency.on = false; lab.sal = null; lab.prof.reset(lab.world.time); lab.setMode('auto'); });
  await p.waitForTimeout(4000);
  console.log('끈 상태 계산 횟수:', await ev(() => lab.prof.report(lab.world.time).calls.saliency || 0));
  console.log('errors:', errs.length ? errs.slice(0, 5) : '없음');
  await ctx.close();
})();
