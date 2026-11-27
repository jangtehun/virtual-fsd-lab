// 기존 모방학습(BC) 엔진의 자동 성장 루프가 실제로 모델을 갱신하는지 점검 (축소 설정)
//  수집 800프레임 → 초기 BC → 벤치 → DAgger 20초 → 재학습 → 벤치. 단계마다 가중치 지문(합·노름)과 벤치 기록을 남긴다.
// 사용: PORT=5176 node tests/verify-bc-loop.cjs
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1200, height: 800 } });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message));
  await p.goto(`http://localhost:${process.env.PORT || 5176}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  await p.selectOption('#engineSel', 'bc');
  await p.evaluate(() => {
    const C = window.__CONFIG; C.eval.seconds = 30; C.dagger.roundSeconds = 20;
    lab.settings.collectTarget = 800; lab.settings.epochs = 2; lab.settings.autoRounds = 1; lab.timeScale = 8;
    window.__fp = () => { const ws = lab.aiModel.getWeights(); let s = 0, n2 = 0, k = 0; for (const w of ws) { const d = w.dataSync(); for (let i = 0; i < d.length; i += 7) { s += d[i]; n2 += d[i] * d[i]; k++; } } return { sum: +s.toFixed(5), norm: +Math.sqrt(n2).toFixed(5), sampled: k }; };
    window.__log = []; const t0 = performance.now();
    window.__fpTimer = setInterval(() => { const ph = lab.loop ? lab.loop.phase : 'done'; const last = window.__log[window.__log.length - 1]; if (!last || last.phase !== ph) window.__log.push({ phase: ph, t: Math.round((performance.now() - t0) / 1000), fp: window.__fp(), ai: lab.aiVersion, data: lab.aiDS.count, evals: lab.state.evalRecords.length }); }, 500);
    lab.autoLoop(1);
  });
  await p.waitForFunction(() => window.__log.length > 1 && !lab.loop, null, { timeout: 3600000, polling: 2000 });
  const r = await p.evaluate(() => ({ log: window.__log, evals: lab.state.evalRecords.slice(-3), loss: lab.state.lossHistory.slice(-4) }));
  console.log(JSON.stringify(r, null, 1), errs.length ? errs.slice(0, 3) : '오류 없음');
  await b.close();
})();
