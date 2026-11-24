const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 1400, height: 900 } });
  await p.goto('http://localhost:5173/'); await p.waitForFunction(() => window.lab); await p.waitForTimeout(4000);
  console.log(await p.evaluate(async () => {
    lab.paused = true;
    const tf = window.__tf; const obs = lab.lastObs; const m = lab.aiModel;
    const N = 60, res = {};
    const time = async (name, fn) => { for (let i = 0; i < 5; i++) await fn(); const t0 = performance.now(); let out; for (let i = 0; i < N; i++) out = await fn(); res[name] = { ms: +((performance.now() - t0) / N).toFixed(2), out: Array.from(out).map(v => +v.toFixed(6)) }; };
    await time('predict+dataSync (현재)', () => lab.predict(obs));
    await time('execute+dataSync', () => lab.predictFast ? lab.predictFast(obs) : null);
    await time('execute+await data()', () => lab.predictAsync ? lab.predictAsync(obs) : null);
    return res;
  }));
  await b.close();
})();
