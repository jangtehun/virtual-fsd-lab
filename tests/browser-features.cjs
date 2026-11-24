// 브라우저 기능 검증 (Playwright + SwiftShader WebGL)
//  - 구형식 저장 데이터/모델 마이그레이션 안내, 저장소 탭
//  - 데이터 수집(10차원 레이블·3프레임 스태킹) → 학습 → 자율주행 HUD(AI 내부 인식) → DAgger 사고 재연(스냅샷 복원)
//  - 회전 중 방향지시등 스크린샷, 벤치마크 결정론
//  - 콘솔 에러 / WebGL 경고 수집
// 사용: node tests/browser-features.cjs [프로필 경로]
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
(async () => {
  const profile = process.argv[2] || SP + '/profile-features';
  const ctx = await chromium.launchPersistentContext(profile, { viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const page = ctx.pages()[0] || await ctx.newPage();
  const errors = [], warns = [];
  page.on('pageerror', (e) => errors.push('PAGEERROR: ' + e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); else if (m.type() === 'warning' && /webgl|shader|GL_|THREE/i.test(m.text())) warns.push(m.text()); });
  const ev = (f, a) => page.evaluate(f, a);
  const step = (s) => console.log(`\n== ${s}`);
  await page.goto('http://localhost:5173/');
  await page.waitForFunction(() => window.lab && lab.log.length > 0, null, { timeout: 60000 });
  await page.waitForTimeout(4000);
  step('초기화 로그');
  console.log(await ev(() => lab.log.map((l) => `[${l.kind}] ${l.msg}`).reverse().join('\n')));

  step('저장소 탭 열기 (kind 오류 여부)');
  await page.click('#tabs button[data-tab="storage"]');
  await page.waitForTimeout(1500);
  console.log(await ev(() => document.getElementById('versionLists').innerText.slice(0, 300)));

  step('데이터 수집 (8×, 900프레임)');
  const tc = Date.now();
  await ev(() => { lab.aiDS.clear(); lab.npcDS.clear(); lab.timeScale = 8; lab.settings.collectTarget = 900; lab.setMode('collect'); });
  await page.waitForFunction(() => lab.aiDS.count >= 900, null, { timeout: 900000, polling: 1000 });
  await ev(() => lab.setMode('expert'));
  console.log(await ev(() => {
    const ds = lab.aiDS, y = [], light = [0, 0, 0, 0];
    for (let i = 0; i < ds.count; i++) { const [c, k] = ds._loc(i); const v = ds.chunks[c].y.subarray(k * 10, k * 10 + 10); light[[6, 7, 8, 9].findIndex((j) => v[j] === 1)]++; if (i < 2) y.push(Array.from(v).map((x) => +x.toFixed(2))); }
    return { frames: ds.count, vecDim: ds.vecDim, outDim: ds.outDim, npc: lab.npcDS.count, lightLabels: light, sample: y, simTime: lab.world.time.toFixed(0) };
  }), `${((Date.now() - tc) / 1000).toFixed(0)}s`);

  step('실험용 AI 학습 (2에포크, 보조 헤드 지표)');
  await ev(() => { lab.paused = true; lab.settings.fromScratch = true; });
  await ev(() => lab.trainAI(2, '기능 검증'));
  console.log(await ev(() => lab.state.lossHistory.filter((h) => h.model === 'ai').slice(-2).map((h) => `v${h.version} ep${h.epoch} train ${h.train.toFixed(4)} val ${h.val.toFixed(4)} 제어 ${h.valCtrl?.toFixed(4)} 신호 ${(h.lightAcc * 100).toFixed(0)}% 차선MAE ${(h.laneMAE * 100).toFixed(0)}cm`)));
  console.log(await ev(() => document.getElementById('trainInfo').innerText.split('\n').filter((l) => /보조|모델/.test(l)).join(' | ')));

  step('자율주행 15초 (AI 내부 인식 HUD)');
  await ev(() => { lab.paused = false; lab.timeScale = 2; lab.setMode('auto'); });
  await page.waitForTimeout(15000);
  console.log(await ev(() => ({ aiPerc: lab.aiPerc && { lane: lab.aiPerc.lane.toFixed(2), light: lab.aiPerc.lightClass, conf: lab.aiPerc.lightConf.toFixed(2), ttc: lab.aiPerc.ttc.toFixed(2) }, outLen: lab.aiOut.length, metrics: lab.metrics.summary().distance.toFixed(0) + 'm' })));
  console.log(await ev(() => document.getElementById('percTable').innerText.replace(/\t/g, ' | ')));
  await page.screenshot({ path: SP + '/feat-auto.png' });

  step('DAgger: 사고 → 재연(스냅샷+내비 복원) → 즉시 교정');
  await ev(() => { lab.timeScale = 4; lab.settings.replayDemo = true; lab.settings.instantFineTune = true; lab.setMode('dagger'); lab.daggerTime = 0; });
  try {
    await page.waitForFunction(() => lab.incidents.some((i) => i.learned) && lab.log.some((l) => /재연 시범 완료/.test(l.msg)), null, { timeout: 240000, polling: 500 });
    await page.waitForFunction(() => !lab.blocking && lab.mode === 'dagger', null, { timeout: 120000 });
    console.log(await ev(() => ({ incidents: lab.incidents.slice(0, 3).map((i) => `${i.typeLabel} / 약점:${i.analysis.weakness} / ${i.analysis.advice[1]}`), src: lab.aiDS.sourceCounts(), log: lab.log.filter((l) => /재연|교정|피드백/.test(l.msg)).slice(0, 4).map((l) => l.msg) })));
  } catch (e) { console.log('DAgger 사고 대기 시간 초과:', e.message); }

  step('회전 중 방향지시등 스크린샷 (전문가 주행 1×)');
  await ev(() => { lab.setMode('expert'); lab.timeScale = 4; lab.view.cameraMode = 'chase'; });
  try {
    await page.waitForFunction(() => lab.world.ego.blinker !== 0 && lab.world.network.isConnector(lab.world.ego.route.path), null, { timeout: 240000, polling: 100 });
    await ev(() => { lab.timeScale = 1; });
    await page.waitForTimeout(700);
    await page.screenshot({ path: SP + '/feat-turn.png' });
    console.log(await ev(() => ({ blinker: lab.world.ego.blinker, conn: lab.world.ego.route.path, nav: lab.nav.turnCmd, navText: document.getElementById('ctrlTable').innerText.split('\n').find((l) => /내비/.test(l)) })));
  } catch (e) { console.log('회전 대기 시간 초과'); }
  // 고장 차량 비상등
  try {
    await ev(() => { lab.timeScale = 8; });
    await page.waitForFunction(() => { const b = lab.world.cars.find((c) => c.broken); return b && Math.hypot(b.x - lab.world.ego.x, b.z - lab.world.ego.z) < 30; }, null, { timeout: 300000, polling: 100 });
    await ev(() => { lab.timeScale = 1; });
    await page.waitForTimeout(500);
    await page.screenshot({ path: SP + '/feat-broken.png' });
    console.log('고장 차량 근접 스크린샷 저장');
  } catch (e) { console.log('고장 차량 대기 시간 초과'); }

  step('벤치마크 결정론 (20초 × 2회)');
  await ev(() => { window.__cfg = window.__cfg || {}; });
  const runBench = () => ev(async () => {
    const { CONFIG } = await import('/src/config.js');
    CONFIG.eval.seconds = 20; lab.timeScale = 8; lab.startBenchmark();
    await new Promise((r) => { const t = setInterval(() => { if (lab.mode !== 'bench') { clearInterval(t); r(); } }, 200); });
    const r = lab.state.evalRecords[lab.state.evalRecords.length - 1];
    return `거리 ${r.distance.toFixed(3)}m 충돌 ${r.collisions} 이탈 ${r.offroads} 차선이탈 ${r.laneDepartures} 회전 ${r.turnsOk}/${r.missedTurns} 돌발 ${r.hazardFails}/${r.hazards}`;
  });
  const b1 = await runBench(), b2 = await runBench();
  console.log(b1, '\n' + b2, b1 === b2 ? '→ 동일 (결정론 OK)' : '→ 다름');

  step('콘솔 에러 / WebGL 경고');
  console.log('errors:', errors.length ? errors.slice(0, 10) : '없음');
  console.log('webgl warnings:', warns.length ? warns.slice(0, 10) : '없음');
  await ctx.close();
})();
