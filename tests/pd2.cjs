// 같은 월드 상태에서 두 빌드의 센서 카메라 이미지를 비교
const { chromium } = require('playwright');
async function grab(url) {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const p = await b.newPage({ viewport: { width: 1400, height: 900 } });
  await p.addInitScript((h) => { window.HIDE = h; }, process.env.HIDE || ""); await p.goto(url); await p.waitForFunction(() => window.lab); await p.waitForTimeout(3000);
  const imgs = await p.evaluate(() => {
    lab.paused = true; if (window.HIDE && lab.view.pedBody) { if (HIDE.includes("p")) lab.view.pedBody.visible = lab.view.pedLegs.visible = false; if (HIDE.includes("n")) lab.view.npcBody.visible = lab.view.npcBrake.visible = false; if (HIDE.includes("l")) lab.view.lampMesh.visible = false; } lab.world.reset(4242); lab.respawnEgo(false); lab.mode = 'expert';
    const out = [];
    for (let i = 0; i < 400; i++) { lab.simStep(1 / 30); if (i % 40 === 1) out.push(Array.from(lab.lastObs.image)); }
    return out;
  });
  await b.close(); return imgs;
}
(async () => {
  const A = await grab(process.argv[2]), B = await grab(process.argv[3]);
  require("fs").writeFileSync("/tmp/claude-0/pix.json", JSON.stringify({A: A[2], B: B[2], A4: A[4], B4: B[4]}));
  A.forEach((a, k) => {
    let n = 0, mx = 0; const where = {};
    for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - B[k][i]); if (d) { n++; mx = Math.max(mx, d); const y = Math.floor(i / 192); where[y] = (where[y] || 0) + 1; } }
    console.log(`frame ${k}: diff values ${n}, max ${mx}, rows ${Object.keys(where).slice(0, 12).join(',')}`);
  });
})();
