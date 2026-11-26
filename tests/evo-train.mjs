// 자가진화 v2 Node 학습 실행기 (1단계: 카메라 없음 → CPU 워커 병렬)
// 사용: GENS=200 WORKERS=4 OUT=evo-s1 node tests/evo-train.mjs
//  - 매 세대 기록을 <OUT>-log.json, 진화 상태를 <OUT>-state.json (브라우저 저장 형식과 같음)으로 저장
//  - 1단계 졸업(검증 8 + 시험 8 통과) 시 중단. 평균 θ를 <OUT>-mean-theta.json(챔피언 파일 형식)으로 저장
import { Worker } from 'node:worker_threads';
import fs from 'node:fs';
import os from 'node:os';
import { CONFIG } from '../src/config.js';
import { EvoTrainer, summarize, graduationCheck } from '../src/ai/evoTrainer.js';
import { brainToJSON } from '../src/ai/evoBrain.js';
import { STAGES } from '../src/ai/scenarios.js';

const SP = '/tmp/claude-0/-home-user/ff149883-4a25-5094-892c-68981cbbdb3d/scratchpad';
const GENS = Number(process.env.GENS || 200), NW = Number(process.env.WORKERS || os.cpus().length), OUT = `${SP}/${process.env.OUT || 'evo-s1'}`;
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);

const workers = Array.from({ length: NW }, () => new Worker(new URL('./evo-worker.mjs', import.meta.url)));
let seq = 0;
const pending = new Map();
for (const w of workers) w.on('message', (m) => { const p = pending.get(m.id); pending.delete(m.id); p(m.out); });
// 작업을 워커들에 동적으로 분배 (끝난 워커가 다음 묶음을 가져감), 결과 순서 유지
async function evaluator(jobs, onProgress) {
  const out = new Array(jobs.length); let next = 0, done = 0;
  const CH = 2;
  await Promise.all(workers.map(async (w) => {
    while (next < jobs.length) {
      const a = next; next += CH;
      const batch = jobs.slice(a, a + CH).map((j) => ({ params: j.params.buffer.slice(0), seed: j.seed, stage: j.stage, expert: j.expert, opts: j.opts }));
      const id = ++seq;
      const res = await new Promise((r) => { pending.set(id, r); w.postMessage({ id, jobs: batch }); });
      res.forEach((r, i) => { out[a + i] = r; });
      done += res.length; onProgress && onProgress(done);
    }
  }));
  return out;
}

// 실험용 덮어쓰기: POP(개체 수), SIGMA, LR, HARSH(시작 혹독도), RAMP=1(혹독도 상승)
if (process.env.POP) CONFIG.evo.population = Number(process.env.POP);
if (process.env.SIGMA) CONFIG.evo.sigma = Number(process.env.SIGMA);
if (process.env.LR) CONFIG.evo.learningRate = Number(process.env.LR);
if (process.env.HARSH) CONFIG.evo.harshStart = Number(process.env.HARSH);
if (process.env.RAMP) CONFIG.evo.harshRamp = process.env.RAMP === '1';
// 채점 완화 진단 (졸업 판정은 그대로): DEPART(m), DEPARTSEC, LANESIG
import { STAGES as _ST } from '../src/ai/scenarios.js';
if (process.env.DEPART) _ST[1].grade.departM = Number(process.env.DEPART);
if (process.env.DEPARTSEC) _ST[1].grade.departSec = Number(process.env.DEPARTSEC);
if (process.env.LANESIG) _ST[1].grade.laneSigma = Number(process.env.LANESIG);
if (process.env.TRACK_LANES) _ST[1].trackLanes = Number(process.env.TRACK_LANES);
const tr = new EvoTrainer(null, evaluator);
tr.autoPromote = false;
// RESUME=<state.json>: 저장된 진화 상태에서 이어서 / NOSTOP=1: 졸업 후에도 계속 (같은 단계)
if (process.env.RESUME) tr.deserialize(JSON.parse(fs.readFileSync(process.env.RESUME, 'utf8')));
tr.onLog = (m) => log(m);
const fmt = (x, d = 1) => (x === null || x === undefined ? '-' : x.toFixed(d));
(async () => {
  log(`1단계 진화 시작: 워커 ${NW} · 개체 ${CONFIG.evo.population} · σ ${CONFIG.evo.sigma} · 시나리오 ${CONFIG.evo.scenarios} · 검증 ${CONFIG.evo.valSeeds.length} · 활성 파라미터 ${tr.idx.length}/${tr.n}`);
  // 기준선: 전문가(특권 정보 사용 제어)를 같은 검증 시드·같은 채점으로
  const ex = summarize(await evaluator(tr.valSeeds().map((sd) => ({ params: tr.theta, seed: sd, stage: 1, expert: true }))));
  log(`전문가 기준선 (검증 8): 차선 오차 ${fmt(ex.laneErrCm)}cm 최대 ${fmt(ex.laneMaxCm, 0)}cm 이탈 ${ex.departures} 평균 ${fmt(ex.dist, 0)}m corr ${fmt(ex.corr, 2)} corrFF ${fmt(ex.corrFF, 2)} 복귀 최대 ${fmt(ex.recoveryMax, 2)}s 점수 ${fmt(ex.score, 0)}`, JSON.stringify(ex.deaths), '졸업판정', graduationCheck(1, ex).pass);
  const g0 = summarize(await evaluator(tr.valSeeds().map((sd) => ({ params: tr.theta, seed: sd, stage: 1 }))));
  log(`무학습 θ0 (검증 8): 차선 오차 ${fmt(g0.laneErrCm)}cm 평균 ${fmt(g0.dist, 0)}m 점수 ${fmt(g0.score, 0)}`, JSON.stringify(g0.deaths));
  const meta = { expert: ex, gen0: g0, config: { ...CONFIG.evo }, stage1: { grade: STAGES[1].grade, graduation: STAGES[1].graduation } };
  for (let i = 0; i < GENS; i++) {
    const r = await tr.generation();
    const v = r.vm;
    log(`세대 ${r.gen}${r.harsh < 1 ? ` [혹독도 ${r.harsh}]` : ''}: 최고 ${fmt(r.best, 0)} 평균 ${fmt(r.mean, 0)} | 검증θ 점수 ${fmt(r.valMean, 0)} 주행 ${fmt(v.dist, 0)}m 차선 ${fmt(v.laneErrCm)}cm 이탈 ${v.departures} corr ${fmt(v.corr, 2)}/${fmt(v.corrFF, 2)} 복귀 ${fmt(v.recoveryMax, 1)}s | 챔피언 ${fmt(r.champ, 0)}${r.newChamp ? '★' : ''} | ${r.sec}s`, JSON.stringify(v.deaths), r.grad ? `졸업시험 ${r.grad.testPass ? '통과' : '불합격'} ${JSON.stringify(r.grad.test.map((x) => [x.k, x.v === null ? null : +(+x.v).toFixed(2), x.ok]))}` : '');
    fs.writeFileSync(`${OUT}-log.json`, JSON.stringify({ ...meta, history: tr.history, graduations: tr.graduations.map((g) => ({ ...g, params: undefined })), totals: { ep: tr.totalEpisodes, sim: tr.totalSimSec, wall: tr.totalWallSec } }, null, 1));
    if (i % 5 === 4 || (tr.graduations.length && !process.env.NOSTOP)) fs.writeFileSync(`${OUT}-state.json`, JSON.stringify(tr.serialize()));
    if (tr.graduations.length && !process.env.NOSTOP) { log('1단계 졸업 → 중단'); break; }
  }
  fs.writeFileSync(`${OUT}-state.json`, JSON.stringify(tr.serialize()));
  fs.writeFileSync(`${OUT}-mean-theta.json`, JSON.stringify(brainToJSON(tr.theta, { stage: 1, gen: tr.gen, from: '평균 θ (Node 1단계 진화)', score: tr.lastGen && tr.lastGen.valMean })));
  log('완료', JSON.stringify({ ep: tr.totalEpisodes, simH: +(tr.totalSimSec / 3600).toFixed(2), wallMin: +(tr.totalWallSec / 60).toFixed(1) }));
  for (const w of workers) w.terminate();
})().catch((e) => { console.error('실패:', e); process.exit(1); });
