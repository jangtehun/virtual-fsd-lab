// 자가진화 엔진 브라우저 검증·장시간 실행: 결정론(같은 시드 = 같은 점수) → UI [진화 시작] → 세대 기록 덤프 → 챔피언 관전 스크린샷
// 사용: PORT=5175 MINUTES=60 OUT=evo-run.json node tests/evo-run.cjs
const { chromium } = require('playwright');
const fs = require('fs');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const PORT = process.env.PORT || 5175, MIN = Number(process.env.MINUTES || 10), OUT = `${SP}/${process.env.OUT || 'evo-run.json'}`;
const PROFILE = process.env.PROFILE || 'profile-evo';
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
(async () => {
  const ctx = await chromium.launchPersistentContext(`${SP}/${PROFILE}`, { viewport: { width: 1400, height: 900 }, deviceScaleFactor: 1, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = ctx.pages()[0] || await ctx.newPage();
  const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto(`http://localhost:${PORT}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  // 1) 결정론: 같은 가중치·같은 시드 두 번 → 같은 점수, 다른 시드 → 다른 점수
  if (!process.env.SKIP_DET) {
    const det = await p.evaluate(async () => {
      lab.paused = true;
      const T = await import('/src/ai/evoTrainer.js'); const B = await import('/src/ai/evoBrain.js');
      const prm = B.EvoBrain.randomParams(T.makeGauss(5));
      const run = (sd) => { const e = new T.EvoEpisode(prm, sd, lab.view, { seconds: 15 }); while (!e.run(30)); return e.result(); };
      const a = run(700001), b = run(700001), c = run(424242);
      lab.paused = false;
      return { a: [a.score, a.time, a.death], b: [b.score, b.time, b.death], c: [c.score, c.time, c.death] };
    });
    log('결정론', JSON.stringify(det));
    if (det.a[0] !== det.b[0]) throw new Error('같은 시드인데 점수가 다름');
  }
  // 2) UI: 엔진 기본값, 진화 시작 버튼
  const ui = await p.evaluate(() => ({ engine: document.getElementById('engineSel').value, body: document.body.className, tab: document.querySelector('#tabs button.on').dataset.tab }));
  log('UI', JSON.stringify(ui));
  await p.click('#toolbar button[data-evo="toggle"]');
  const t0 = Date.now(); let lastGen = -1;
  while (Date.now() - t0 < MIN * 60000) {
    await p.waitForTimeout(20000);
    const st = await p.evaluate(() => ({ gen: lab.evo.gen, h: lab.evo.history.slice(-3), running: lab.evo.running, mode: lab.mode, champ: lab.evo.champion && { s: lab.evo.champion.score, g: lab.evo.champion.gen, from: lab.evo.champion.from } }));
    if (!st.running) throw new Error('진화가 멈춤: ' + JSON.stringify(errs.slice(0, 3)));
    for (const h of st.h) if (h.gen > lastGen) { lastGen = h.gen; log(`세대 ${h.gen}: 최고 ${h.best.toFixed(1)} 평균 ${h.mean.toFixed(1)} 검증(평균θ) ${h.valMean.toFixed(1)} 챔피언 ${h.champ.toFixed(1)}${h.newChamp ? ' ★' : ''} 평균주행 ${h.dist}m 검증주행 ${h.valDist}m ${h.sec}s`, JSON.stringify(h.deaths)); }
    fs.writeFileSync(OUT, JSON.stringify(await p.evaluate(() => ({ history: lab.evo.history, champion: lab.evo.champion && { score: lab.evo.champion.score, gen: lab.evo.champion.gen, from: lab.evo.champion.from, runs: lab.evo.champion.runs }, totals: { ep: lab.evo.totalEpisodes, sim: lab.evo.totalSimSec, wall: lab.evo.totalWallSec } })), null, 1));
  }
  await p.screenshot({ path: `${SP}/evo-dashboard.png` });
  // 3) 챔피언 관전
  await p.click('#toolbar button[data-evo="watch"]');
  await p.waitForTimeout(25000);
  const w = await p.evaluate(() => ({ mode: lab.mode, driver: lab.world.ego.driver, watch: lab.evoWatch, evoPaused: lab.evo.paused }));
  log('관전', JSON.stringify(w));
  await p.screenshot({ path: `${SP}/evo-watch.png` });
  log('오류:', errs.length ? errs.slice(0, 5) : '없음');
  await ctx.close();
})().catch((e) => { console.error('실패:', e); process.exit(1); });
