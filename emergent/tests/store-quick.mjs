import { loadEngine } from './emergence-tests-lib.mjs';
const E = loadEngine();
const cfg = JSON.parse(process.argv[2] || '{}'), T = +(process.argv[3] || 30000), seeds = (process.argv[4] || '1,2,3').split(',').map(Number);
for (const seed of seeds) {
  const sim = E.createSim(seed, cfg); let minPop = 1e9, stSum = 0, stN = 0, wDeaths = 0, lastDeaths = 0, ph = [];
  for (let t = 0; t < T; t++) { sim.step(); if (sim.agents.length < minPop) minPop = sim.agents.length; if (t % 100 === 0) { stSum += sim.store; stN++; } if (t % 5000 === 4999) ph.push(sim.agents.length + '/' + sim.store.toFixed(0)); }
  const S = sim.stats, ag = sim.agents, tot = S.actTicks.reduce((a, b) => a + b);
  console.log(`seed ${seed} pop ${ag.length} min ${minPop} b/d ${S.births}/${S.deaths} starve ${S.deathsBy.starvation} | store avg ${(stSum / stN).toFixed(1)} dep ${S.deposits}(${S.depositAmt.toFixed(0)}) wd ${S.withdraws}(${S.withdrawAmt.toFixed(0)}) spoil ${S.spoiled.toFixed(1)} accuse ${S.accusations} punish ${S.punishments} fights ${S.fights} | contrib% ${(S.actTicks[10] / tot * 100).toFixed(2)} wd% ${(S.actTicks[11] / tot * 100).toFixed(2)} | ${ph.join(' ')}`);
}
