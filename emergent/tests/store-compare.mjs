import { loadEngine } from './emergence-tests-lib.mjs';
const E = loadEngine();
const cfg = JSON.parse(process.argv[2] || '{}'), T = +(process.argv[3] || 40000), seeds = (process.argv[4] || '1,2,3,4,5').split(',').map(Number);
const rows = [];
for (const seed of seeds) {
  const sim = E.createSim(seed, cfg); let minPop = 1e9, popSum = 0, n = 0, wStarve = 0, extinct = false;
  sim.hook = (type, d, s) => { if (type === 'death' && d.cause === 'starvation' && s.season() === 3) wStarve++; };
  for (let t = 0; t < T; t++) { sim.step(); if (sim.agents.length < minPop) minPop = sim.agents.length; if (t % 200 === 0) { popSum += sim.agents.length; n++; } if (!sim.agents.length) { extinct = true; break; } }
  const S = sim.stats; rows.push({ seed, pop: sim.agents.length, minPop, meanPop: popSum / n, starve: S.deathsBy.starvation, winterStarve: wStarve, deaths: S.deaths, dep: S.depositAmt, wd: S.withdrawAmt, acc: S.accusations, pun: S.punishments, extinct });
}
const m = (k) => (rows.reduce((a, r) => a + r[k], 0) / rows.length).toFixed(1);
console.log(JSON.stringify(cfg), 'meanPop', m('meanPop'), 'minPop', m('minPop'), 'starve', m('starve'), 'winterStarve', m('winterStarve'), 'wd', m('wd'), 'dep', m('dep'), 'acc', m('acc'), 'pun', m('pun'), 'extinct', rows.filter(r => r.extinct).length + '/' + rows.length);
