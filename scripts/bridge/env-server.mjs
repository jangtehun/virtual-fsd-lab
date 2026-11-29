// JS ↔ Python 최소 연결: 기존 DrivingEnv(물리·센서·시나리오·보상·종료 조건)를 그대로 쓰는 환경 서버
//  표준입력/표준출력, 한 줄 = JSON 한 개. 한 프로세스가 여러 환경(n)을 들고 배치로 step 한다.
//  관측: Float32Array 원본 비트를 base64로 전달(정밀도 손실 없음). norm 옵션이면 기존 ObsNorm(모델 JSON의 obsNorm)을 JS에서 그대로 적용
//  명령:
//   {"cmd":"make","n":4,"norm":"public/models/ppo-l3-candidate.json"|null,"priv":false}
//   {"cmd":"reset","i":0,"seed":123,"level":3}            → {"obs":b64,"priv"?:b64}
//   {"cmd":"step","actions":[[steer,accel],...]}           → {"r":[{obs,reward,terminated,truncated,reason,t}...]}  (자동 리셋 없음 — Python이 reset 명령)
//   {"cmd":"info"}  → {"obsN","actN","privN","accelScale","dt","decisionHz"}
//   {"cmd":"policy","file":"…","i":0}  → 현재 관측에 대한 JSPolicy 출력(검증용)
//   {"cmd":"close"}
//  행동은 기존과 같은 2차원 [조향 −1..1, 종방향 −1..1(× ACCEL_SCALE m/s², 페달 변환은 env 내부)]
import fs from 'node:fs';
import readline from 'node:readline';
import { DrivingEnv, ACT_N, ACCEL_SCALE, PRIV_N } from '../../src/rl/env.js';
import { OBS_N, ObsNorm } from '../../src/rl/obs.js';
import { policyFromJSON } from '../../src/rl/ppo.js';

let envs = [], norm = null, wantPriv = false, last = [];
const b64 = (f32) => Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength).toString('base64');
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const obsOf = (i, raw) => (norm ? norm.apply(raw, new Float32Array(OBS_N)) : Float32Array.from(raw));
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  let m; try { m = JSON.parse(line); } catch (e) { out({ error: 'bad json' }); return; }
  try {
    if (m.cmd === 'make') {
      envs = Array.from({ length: m.n || 1 }, () => new DrivingEnv(m.envOpts || {})); last = envs.map(() => null);
      norm = m.norm ? ObsNorm.fromJSON(JSON.parse(fs.readFileSync(m.norm, 'utf8')).obsNorm) : null; wantPriv = !!m.priv;
      out({ ok: true, n: envs.length, normalized: !!norm });
    } else if (m.cmd === 'info') {
      const e = envs[0] || new DrivingEnv(); out({ obsN: OBS_N, actN: ACT_N, privN: PRIV_N, accelScale: ACCEL_SCALE, dt: e.dt, sub: e.sub, decisionHz: 1 / (e.dt * e.sub) });
    } else if (m.cmd === 'reset') {
      const e = envs[m.i], raw = m.scenario ? e.resetScenario(m.scenario) : e.reset(m.seed, m.level); last[m.i] = raw;
      const r = { obs: b64(obsOf(m.i, raw)) }; if (wantPriv) r.priv = b64(e.privileged()); out(r);
    } else if (m.cmd === 'step') {
      const res = m.actions.map((a, i) => {
        const e = envs[i], s = e.step([a[0], a[1]]); last[i] = s.obs;
        const o = { obs: b64(obsOf(i, s.obs)), reward: s.reward, terminated: !!s.done, truncated: !!s.truncated, reason: s.info.reason || null, t: e.t };
        if (wantPriv) o.priv = b64(e.privileged());
        return o;
      });
      out({ r: res });
    } else if (m.cmd === 'policy') {
      const J = JSON.parse(fs.readFileSync(m.file, 'utf8')), pi = policyFromJSON(J), nm = ObsNorm.fromJSON(J.obsNorm);
      const x = nm.apply(last[m.i], new Float32Array(OBS_N)); out({ mu: Array.from(pi.forward(x)) });
    } else if (m.cmd === 'close') { out({ ok: true }); process.exit(0); }
    else out({ error: 'unknown cmd' });
  } catch (e) { out({ error: String(e && e.stack || e) }); }
});
