// 폐루프(AI 주행 중) 보조 인지 헤드 정확도 측정: 예측 차선 오차/곡률 vs 실제 (하이브리드 제어기 타당성 확인)
// 사용: PROFILE=profile-map VERSIONS=1 SEEDS=2 PORT=5174 node tests/perc-probe.cjs
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const PROFILE = process.env.PROFILE || 'profile-map', VERS = (process.env.VERSIONS || '1').split(',').map(Number);
const NSEEDS = Number(process.env.SEEDS || 2), PORT = process.env.PORT || 5174, MODE = process.env.MODE;
(async () => {
  const ctx = await chromium.launchPersistentContext(`${SP}/${PROFILE}`, { viewport: { width: 1400, height: 900 }, args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  await ctx.addInitScript(() => { try { localStorage.setItem('vfsd-viewport', 'off'); } catch { /* */ } });
  const p = ctx.pages()[0] || await ctx.newPage();
  await p.goto(`http://localhost:${PORT}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3, null, { timeout: 120000 });
  await p.evaluate((m) => { lab.saliency.on = false; if (m) window.__CONFIG.control.lateral = m; window.__probe = [];
    const proto = Object.getPrototypeOf(lab.recorder), orig = proto.push;
    proto.push = function (f) { const e = lab.world.ego; window.__probe.push([f.ai[3], f.ai[4], f.label[3], f.label[4], f.turning ? 1 : 0, f.v, Math.abs(e.d - e.refOffset), e.lcDir]); return orig.call(this, f); }; }, MODE || null);
  for (const v of VERS) {
    const ok = await p.evaluate(async (ver) => { await lab.loadAIVersion(ver); return lab.aiVersion === ver; }, v); if (!ok) throw new Error('불러오기 실패 v' + v);
    await p.evaluate(() => { window.__probe = []; });
    for (let k = 0; k < NSEEDS; k++) {
      await p.evaluate(async (sd) => { window.__CONFIG.eval.seed = sd; lab.timeScale = 8; lab.startBenchmark();
        await new Promise((ok) => { const id = setInterval(() => { if (lab.mode !== 'bench') { clearInterval(id); ok(); } }, 500); }); }, 20261124 + k * 7919);
    }
    const P = await p.evaluate(() => window.__probe); require('fs').writeFileSync(`${SP}/probe-${PROFILE}-v${v}.json`, JSON.stringify(P)); console.log(`v${v} 전체 ${P.length}, 정지 비율 ${(P.filter((r) => r[5] <= 1).length / P.length * 100).toFixed(0)}%`);
    const S = 1.5 * 3.5 * 0.5, st = (rows, f) => rows.reduce((a, r) => a + f(r), 0) / rows.length;
    { const h = {}; for (const r of P.filter((r) => !r[4] && r[5] > 1)) { const b = Math.round(r[2] * S / 0.5) * 0.5; h[b] = (h[b] || 0) + 1; } console.log('  부호 있는 차선오차 분포(m):', JSON.stringify(Object.keys(h).map(Number).sort((a, b) => a - b).map((k) => [k, h[k]]))); }
    for (const [nm, rows] of [['직선/커브', P.filter((r) => !r[4] && r[5] > 1)], ['회전', P.filter((r) => r[4] && r[5] > 1)]]) {
      if (!rows.length) continue;
      const mp = st(rows, (r) => r[0]), my = st(rows, (r) => r[2]);
      const cov = st(rows, (r) => (r[0] - mp) * (r[2] - my)), sp = Math.sqrt(st(rows, (r) => (r[0] - mp) ** 2)), sy = Math.sqrt(st(rows, (r) => (r[2] - my) ** 2));
      const cm = st(rows, (r) => r[1]), cy = st(rows, (r) => r[3]);
      const ccov = st(rows, (r) => (r[1] - cm) * (r[3] - cy)), csp = Math.sqrt(st(rows, (r) => (r[1] - cm) ** 2)), csy = Math.sqrt(st(rows, (r) => (r[3] - cy) ** 2));
      console.log(`v${v} ${nm} 지표식|d-ref| ${(st(rows,(r)=>Math.min(2,r[6]))*100).toFixed(0)}cm`, ` n=${rows.length}: 실제|차선오차| ${(st(rows, (r) => Math.abs(r[2])) * S * 100).toFixed(0)}cm, 예측 MAE ${(st(rows, (r) => Math.abs(r[0] - r[2])) * S * 100).toFixed(0)}cm, 상관 ${(cov / sp / sy).toFixed(2)}, 기울기 ${(cov / sy / sy).toFixed(2)} | 곡률 상관 ${(ccov / csp / csy).toFixed(2)} MAE ${st(rows, (r) => Math.abs(r[1] - r[3])).toFixed(3)} 실제|곡률| ${st(rows, (r) => Math.abs(r[3])).toFixed(3)}`);
    }
  }
  await ctx.close();
})().catch((e) => { console.error('실패:', e); process.exit(1); });
