// 저장된 모델 버전들을 다시 벤치마크 (같은 시드 8개) — 새 평가 지표(평균 차선 오차 등)를 기존 모델에도 측정할 때 사용
// 사용: PROFILE=profile-map VERSIONS=1,3,5 OUT=base-rebench.json node tests/rebench.cjs
// 번들 빌드에서도 동작하도록 /src 동적 import 대신 window.__CONFIG 사용
const { chromium } = require('playwright');
const fs = require('fs');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const PROFILE = process.env.PROFILE || 'profile-map', OUT = `${SP}/${process.env.OUT || 'rebench.json'}`;
const VERS = (process.env.VERSIONS || '1').split(',').map(Number), NSEEDS = Number(process.env.SEEDS || 8);
const PORT = process.env.PORT || 5173;
const BLEND = process.env.BLEND;
const LATS = (process.env.LATERAL || 'end2end').split(',');   // 횡방향 제어 방식 목록 (hybrid,end2end)   // 미래 조향 블렌딩 비율 덮어쓰기 (원인 분리 실험)
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
(async () => {
  const ctx = await chromium.launchPersistentContext(`${SP}/${PROFILE}`, { viewport: { width: 1400, height: 900 }, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  await ctx.addInitScript(() => { try { localStorage.setItem('vfsd-viewport', 'off'); } catch { /* */ } });
  const p = ctx.pages()[0] || await ctx.newPage();
  const errs = []; p.on('pageerror', (e) => errs.push(e.message));
  await p.goto(`http://localhost:${PORT}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  await p.evaluate((b) => { lab.saliency.on = false; if (b !== undefined && b !== null) window.__CONFIG.train.steerBlend = Number(b); }, BLEND ?? null);
  if (BLEND !== undefined) log('steerBlend =', BLEND);
  const res = {};
  for (const lat of LATS) for (const v of VERS) {
    await p.evaluate((m) => { window.__CONFIG.control.lateral = m; }, lat);
    const meta = await p.evaluate(async (ver) => { await lab.loadAIVersion(ver); const m = (await lab.listVersions('ai')).find((x) => x.version === ver); return { loaded: lab.aiVersion, note: m && m.note }; }, v);
    if (meta.loaded !== v) throw new Error('불러오기 실패 ' + v);
    log(`v${v} [${lat}] (${meta.note})`);
    const bench = [];
    for (let k = 0; k < NSEEDS; k++) {
      const b = await p.evaluate(async (sd) => {
        window.__CONFIG.eval.seed = sd; lab.timeScale = 8; lab.lastBench = null;
        lab.startBenchmark();
        await new Promise((ok) => { const id = setInterval(() => { if (lab.mode !== 'bench') { clearInterval(id); ok(); } }, 500); });
        return lab.lastBench;
      }, 20261124 + k * 7919);
      bench.push(b);
      log(`  seed${k}: ${b.distance.toFixed(0)}m 충돌 ${b.collisions} 차선 ${b.laneDepartures} 이탈 ${b.offroads} 신호 ${b.redLights} 차선오차 ${(b.laneErrMean * 100).toFixed(0)}cm`);
    }
    res[`v${v}_${lat}`] = { note: meta.note, lateral: lat, version: v, bench };
    fs.writeFileSync(OUT, JSON.stringify(res, null, 1));
  }
  log('완료. 오류:', errs.length ? errs.slice(0, 3) : '없음');
  await ctx.close();
})().catch((e) => { console.error('실패:', e); process.exit(1); });
