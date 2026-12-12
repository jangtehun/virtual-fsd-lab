import fs from 'node:fs'; import vm from 'node:vm';
const src = fs.readFileSync(new URL('../src/engine.js', import.meta.url), 'utf8');
const ctx = { btoa, atob, console }; vm.createContext(ctx); vm.runInContext(src, ctx);
const E = ctx.Emergent;
const seed = +(process.argv[2]||20261212), T = +(process.argv[3]||20000);
const sim = E.createSim(seed);
const t0 = performance.now();
for (let t=0;t<T;t++){ sim.step(); if (t%2000===0){ const s=sim.summary(); const act=new Array(10).fill(0); for(const a of sim.agents) act[a.action]++;
 let fs=0; for(const f of sim.food) fs+=f;
 console.log(t, s.season, 'pop',s.alive,'E',s.avgEnergy.toFixed(2),'H',s.avgHunger.toFixed(2),'grp',s.groups,'bonds',s.bonds,'b/d',s.births,s.deaths,'gen',s.maxGen,'food',fs.toFixed(0),'fights',sim.stats.fights,'shares',sim.stats.shares, act.join(','));}}
console.log('ms/tick', ((performance.now()-t0)/T).toFixed(3), JSON.stringify(sim.stats.deathsBy), 'actTicks', sim.stats.actTicks.map((v,i)=>E.ACT_NAMES[i]+':'+(v/sim.stats.actTicks.reduce((a,b)=>a+b)*100).toFixed(1)).join(' '));
console.log('groupEvents', sim.stats.groupFormed, sim.stats.groupDissolved, sim.stats.groupSplit, sim.stats.groupMerged, 'leaves', sim.stats.leaves, 'signals', sim.stats.signals);
