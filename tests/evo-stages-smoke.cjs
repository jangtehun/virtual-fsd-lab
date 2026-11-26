// 2~4단계 시나리오 스모크 (브라우저 · 카메라 렌더): 에피소드 실행, 이벤트 발생, 정지선 근처 출발 비율, 망원 크롭에 신호등 불빛이 들어오는지
// 사용: PORT=5175 node tests/evo-stages-smoke.cjs
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1200, height: 800 } });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message));
  await p.addInitScript(() => { try { localStorage.setItem('vfsd-viewport', 'off'); } catch {} });
  await p.goto(`http://localhost:${process.env.PORT || 5175}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  const r = await p.evaluate(async () => {
    lab.paused = true;
    const T = await import('/src/ai/evoTrainer.js'), B = await import('/src/ai/evoBrain.js'), S = await import('/src/ai/scenarios.js'), X = await import('/src/agents/expert.js');
    const out = {};
    for (const stage of [2, 3, 4]) {
      const ev = {}; let stopSpawn = 0, n = 6, deaths = {}, teleLit = 0, teleN = 0;
      for (let k = 0; k < n; k++) {
        const ep = new T.EvoEpisode(new Float32Array(B.paramCount()), 5000 + stage * 100 + k, stage, lab.view, { seconds: 25 });
        // 전문가가 운전 (시나리오 확인용 · 채점은 같은 규칙): 실제 AI 입력도 함께 구성됨
        ep.brain.act = (x) => {
          const t0 = B.SEG.tele[0]; let lit = 0; for (let i = 0; i < B.TELE_CROP_N; i += 3) { const R = x[t0 + i], G = x[t0 + i + 1], Bl = x[t0 + i + 2]; if ((R > 0.6 && G < 0.35) || (G > 0.6 && R < 0.4 && Bl < 0.6) || (R > 0.6 && G > 0.45 && Bl < 0.3)) lit++; }
          const sig = X.nextSignal(ep.world, ep.ego); if (sig && sig.stopDist > 0 && sig.stopDist < 60) { teleN++; if (lit > 0) teleLit++; }
          const a = X.expertAction(ep.world, ep.ego); return { steer: a.steer, throttle: a.throttle, brake: a.brake };
        };
        const sig0 = X.nextSignal(ep.world, ep.ego); if (sig0 && sig0.stopDist > 25 && sig0.stopDist < 55) stopSpawn++;
        const orig = ep.world.step.bind(ep.world);
        ep.world.step = (dt) => { orig(dt); for (const e of ep.world.events) if (e.type === 'hazard') ev[e.kind] = (ev[e.kind] || 0) + 1; };
        while (!ep.run(60));
        const res = ep.result(); deaths[res.death] = (deaths[res.death] || 0) + 1;
      }
      out[stage] = { events: ev, stopLineSpawn: `${stopSpawn}/${n}`, deaths, teleLitNearSignal: teleN ? +(teleLit / teleN).toFixed(2) : null };
    }
    return out;
  });
  console.log(JSON.stringify(r, null, 1), errs.length ? errs.slice(0, 3) : '오류 없음');
  await b.close();
})();
