// 학습 동등성: 같은 초기 가중치/데이터/셔플 시드로 syncEveryBatches=1 과 8의 결과 비교
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 1200, height: 800 } });
  await p.goto('http://localhost:5173/'); await p.waitForFunction(() => window.lab); await p.waitForTimeout(3000);
  console.log(JSON.stringify(await p.evaluate(async () => {
    lab.paused = true;
    const tf = window.__tf, ds = lab.aiDS;
    const img = new Uint8Array(ds.imgSize), vec = new Float32Array(ds.vecDim);
    for (let i = 0; i < 640; i++) { for (let k = 0; k < img.length; k += 31) img[k] = (i * 13 + k) & 255; vec[i % 60] = (i % 7) / 7; ds.add(img, vec, [Math.sin(i / 9), (i % 5) / 5, (i % 3) / 3], 1, 0); }
    const init = lab.aiModel.getWeights().map((w) => w.clone());
    const { train } = await import('/src/ml/trainer.js');
    const { CONFIG } = await import('/src/config.js');
    const { rng } = await import('/src/util/math.js');
    const run = async (K) => {
      CONFIG.train.syncEveryBatches = K;
      lab.aiModel.setWeights(init);
      rng.setState(999);
      const r = await train({ model: lab.aiModel, kind: 'ai', dataset: ds, epochs: 2, skipVal: false });
      const w = lab.aiModel.getWeights();
      let sum = 0; for (const t of w) sum += (await t.abs().sum().data())[0];
      return { hist: r.history.map((h) => [h.train, h.val]), weightAbsSum: sum };
    };
    return { K1a: await run(1), K1b: await run(1), K8: await run(8) };
  }), null, 1));
  await b.close();
})();
