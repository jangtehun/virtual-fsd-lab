// Node 워커: 자가진화 에피소드 평가 (카메라 없는 1단계 전용 — 2단계 이상은 브라우저에서 SceneView로)
import { parentPort } from 'node:worker_threads';
import { EvoEpisode } from '../src/ai/evoTrainer.js';
import { expertAction } from '../src/agents/expert.js';
import { STAGES } from '../src/ai/scenarios.js';
// 채점 완화 진단용 환경 변수 (메인 스레드와 동일하게 적용)
if (process.env.DEPART) STAGES[1].grade.departM = Number(process.env.DEPART);
if (process.env.DEPARTSEC) STAGES[1].grade.departSec = Number(process.env.DEPARTSEC);
if (process.env.LANESIG) STAGES[1].grade.laneSigma = Number(process.env.LANESIG);
if (process.env.TRACK_LANES) STAGES[1].trackLanes = Number(process.env.TRACK_LANES);   // 진단: 방향당 차선 수
parentPort.on('message', (msg) => {
  const out = [];
  for (const j of msg.jobs) {
    const ep = new EvoEpisode(new Float32Array(j.params), j.seed, j.stage, null, j.opts || {});
    if (j.expert) ep.brain.act = () => { const a = expertAction(ep.world, ep.ego); return { steer: a.steer, throttle: a.throttle, brake: a.brake }; };
    while (!ep.run(300));
    out.push(ep.result());
  }
  parentPort.postMessage({ id: msg.id, out });
});
