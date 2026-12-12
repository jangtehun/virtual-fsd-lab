import fs from 'node:fs'; import vm from 'node:vm';
const src = fs.readFileSync(new URL('../src/engine.js', import.meta.url), 'utf8');
const ctx = { btoa, atob, console }; vm.createContext(ctx); vm.runInContext(src, ctx);
const E = ctx.Emergent;
const cfg = JSON.parse(process.argv[2] || '{}'); const T = +(process.argv[3] || 30000);
const seeds = (process.argv[4] || '1,2,3,4,5').split(',').map(Number);
for (const seed of seeds) {
  const sim = E.createSim(seed, cfg); const pops = []; let grpSum = 0, grpN = 0, inG = 0;
  for (let t = 0; t < T; t++) { sim.step(); if (t % 5000 === 4999) pops.push(sim.agents.length); if (t % 500 === 0 && t > 3000) { grpSum += sim.groups.length; grpN++; inG += sim.groups.reduce((s, g) => s + g.members.length, 0) / Math.max(1, sim.agents.length); } }
  const at = sim.stats.actTicks, tot = at.reduce((a, b) => a + b) || 1;
  console.log(`seed ${seed} pops ${pops.join(',')} b/d ${sim.stats.births}/${sim.stats.deaths} ${JSON.stringify(sim.stats.deathsBy)} fights ${sim.stats.fights} shares ${sim.stats.shares} grp ${(grpSum / grpN).toFixed(1)} inG ${(inG / grpN * 100).toFixed(0)}% gen ${sim.stats.maxGen} form/diss/split/merge ${sim.stats.groupFormed}/${sim.stats.groupDissolved}/${sim.stats.groupSplit}/${sim.stats.groupMerged} leaves ${sim.stats.leaves}`);
  console.log('   act% ' + at.map((v, i) => E.ACT_NAMES[i].slice(0, 5) + ':' + (v / tot * 100).toFixed(1)).join(' '));
}
