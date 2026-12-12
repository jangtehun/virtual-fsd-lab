// Browser check of the viewing experience: story cards, auto camera, names, tension chips, ego graph, tap-through links.
const { chromium, devices } = require('playwright'); const path = require('path'); const fs = require('fs');
const out = path.resolve(__dirname, 'results');
(async () => {
  const b = await chromium.launch(); const res = {};
  for (const [name, opts] of [['iphone13', devices['iPhone 13']], ['desktop', { viewport: { width: 1400, height: 900 } }]]) {
    const ctx = await b.newContext({ ...opts, deviceScaleFactor: 2 }); const page = await ctx.newPage(); const errors = [];
    page.on('pageerror', e => errors.push(String(e))); page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    await page.goto('file://' + path.resolve(__dirname, '../index.html') + '?seed=33'); await page.waitForTimeout(500);
    await page.click('#speedSeg [data-speed="20"]');
    // run until a score>=2 highlight triggers the auto camera (max 40 s)
    const t0 = Date.now(); let cam = null;
    while (Date.now() - t0 < 40000) { cam = await page.evaluate(() => ({ active: __emergent.cam.active, zoom: __emergent.view.zoom, story: __emergent.sim.story.length, sel: document.getElementById('apHead') ? document.getElementById('apHead').textContent.slice(0, 40) : null })); if (cam.active) break; await page.waitForTimeout(250); }
    res[name] = { cameraTriggered: !!(cam && cam.active), waitedMs: Date.now() - t0 };
    await page.click('#speedSeg [data-speed="0.3"]'); await page.waitForTimeout(2500);
    res[name].afterZoom = await page.evaluate(() => ({ zoom: +__emergent.view.zoom.toFixed(2), selected: document.querySelector('#apHead h3') && document.querySelector('#apHead h3').textContent.trim() }));
    await page.screenshot({ path: path.join(out, `story-${name}.png`), fullPage: name === 'iphone13' });
    res[name].storyCards = await page.evaluate(() => document.querySelectorAll('#story .ev').length);
    res[name].tensionChips = await page.evaluate(() => document.querySelectorAll('#tension .chip').length);
    res[name].egoCanvas = await page.evaluate(() => { const c = document.getElementById('ego'); return !!c && c.width > 0; });
    // card tap → focus; name link tap → select
    await page.evaluate(() => { __emergent.cam.active = false; __emergent.view.zoom = 1; });
    const card = await page.$('#story .ev'); if (card) { await card.scrollIntoViewIfNeeded(); await card.click(); await page.waitForTimeout(300); }
    res[name].cardTapFocused = await page.evaluate(() => __emergent.cam.active);
    res[name].errors = errors; await ctx.close();
  }
  await b.close(); console.log(JSON.stringify(res, null, 1)); fs.writeFileSync(path.join(out, 'browser-story.json'), JSON.stringify(res, null, 1));
})();
