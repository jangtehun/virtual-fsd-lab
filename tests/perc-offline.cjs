// 오프라인(수집 데이터) 보조 차선 오차 헤드 정확도: 예측 vs 정답 상관 (검증 프레임)
// 사용: PROFILE=profile-v2 VERSIONS=1 PORT=5174 node tests/perc-offline.cjs
const { chromium } = require('playwright');
const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const PROFILE = process.env.PROFILE || 'profile-v2', VERS = (process.env.VERSIONS || '1').split(',').map(Number), PORT = process.env.PORT || 5174;
(async () => {
  const ctx = await chromium.launchPersistentContext(`${SP}/${PROFILE}`, { args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  await ctx.addInitScript(() => { try { localStorage.setItem('vfsd-viewport', 'off'); } catch { /* */ } });
  const p = ctx.pages()[0] || await ctx.newPage();
  await p.goto(`http://localhost:${PORT}/`);
  await p.waitForFunction(() => window.lab && lab.world.time > 0.3 && lab.aiDS.count > 0, null, { timeout: 180000 });
  for (const v of VERS) {
    const r = await p.evaluate(async (ver) => {
      lab.setMode && lab.setMode('expert'); lab.paused = true;
      await lab.loadAIVersion(ver); if (lab.aiVersion !== ver) return 'load fail';
      const ds = lab.aiDS, out = [];
      for (let i = 0; i < ds.count && out.length < 1500; i += 7) {
        const [c, k] = ds._loc(i), ch = ds.chunks[c];
        const image = ch.img.subarray(k * ds.imgSize, (k + 1) * ds.imgSize), vec = ch.vec.subarray(k * ds.vecDim, (k + 1) * ds.vecDim);
        const o = lab.predictFast({ image, vec });
        out.push([o[3], ch.y[k * ds.outDim + 3], ch.val[k], ch.w[k]]);
        if (out.length % 200 === 0) await new Promise((ok) => setTimeout(ok, 0));
      }
      return out;
    }, v);
    if (typeof r === 'string') { console.log(r); continue; }
    const S = 2.625, corr = (a, b) => { const n = a.length, ma = a.reduce((x, y) => x + y) / n, mb = b.reduce((x, y) => x + y) / n; let c = 0, sa = 0, sb = 0; for (let i = 0; i < n; i++) { c += (a[i] - ma) * (b[i] - mb); sa += (a[i] - ma) ** 2; sb += (b[i] - mb) ** 2; } return c / Math.sqrt(sa * sb); };
    for (const [nm, R] of [['학습', r.filter((x) => !x[2])], ['검증', r.filter((x) => x[2])], ['DART 복귀(w=2.5)', r.filter((x) => x[3] === 2.5)]]) {
      if (R.length < 10) continue;
      const a = R.map((x) => x[0] * S), b = R.map((x) => x[1] * S);
      const mae = a.reduce((s, x, i) => s + Math.abs(x - b[i]), 0) / a.length, base = b.reduce((s, x) => s + Math.abs(x), 0) / b.length;
      console.log(`v${v} ${nm} n=${R.length}: 상관 ${corr(a, b).toFixed(2)} MAE ${(mae * 100).toFixed(0)}cm (항상 0 예측 시 ${(base * 100).toFixed(0)}cm)`);
    }
  }
  await ctx.close();
})().catch((e) => { console.error('실패:', e); process.exit(1); });
