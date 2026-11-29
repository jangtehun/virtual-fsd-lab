"""JS ↔ Python 연결 검증 (학습 없음). 결과: reports/oss_upgrade/smoke/bridge.json
  1 결정론 재현  2 관측·행동 전달 정확성(같은 행동 열 → JS 단독 실행과 단계별 관측 해시·보상 동일)
  3 행동 범위·단위  4 정규화 일치  5 정책 순전파 일치(정확 복제 / float32)  6 결정 주기·종료 조건  7 처리 속도·병렬"""
import hashlib, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from vfsd.bridge import NodeWorker, REPO
from vfsd.policy_io import load_actor, forward_js_exact, forward_f32

OUT = os.path.join(REPO, 'reports', 'oss_upgrade', 'smoke', 'bridge.json')
CAND = 'public/models/ppo-l3-candidate.json'
res, fails = {}, 0
def ok(key, cond, detail):
    global fails
    res[key] = {'pass': bool(cond), 'detail': detail}
    print(('PASS ' if cond else 'FAIL ') + key + ' ' + json.dumps(detail, ensure_ascii=False)[:300])
    if not cond: fails += 1
sha = lambda a: hashlib.sha1(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()
def ref(*args):
    return json.loads(subprocess.run(['node', 'scripts/bridge/ref-rollout.mjs', *map(str, args)], cwd=REPO, capture_output=True, text=True, check=True).stdout)

rng = np.random.default_rng(0)
acts = np.clip(rng.normal(0, 0.4, (400, 2)), -1.2, 1.2)   # 범위 밖 값 포함(클램프 확인)
tmp = os.path.join(REPO, 'reports', 'oss_upgrade', 'smoke', '_acts.json'); os.makedirs(os.path.dirname(tmp), exist_ok=True)
json.dump(acts.tolist(), open(tmp, 'w'))

# 1·2: 같은 행동 열 — 브리지 두 번 vs JS 단독
def bridge_run(seed, level, acts):
    w = NodeWorker(1); o, _ = w.reset(0, seed, level); trace = [sha(o)]; rew = []; end = None
    for a in acts:
        r = w.step([a])[0]; trace.append(sha(r['obs'])); rew.append(r['reward'])
        if r['terminated'] or r['truncated']: end = (r['terminated'], r['truncated'], r['reason']); break
    w.close(); return trace, rew, end
for lv, seed in [(3, 123), (5, 4567), (2, 99)]:
    t1, r1, e1 = bridge_run(seed, lv, acts); t2, r2, e2 = bridge_run(seed, lv, acts)
    ok(f'1_determinism_L{lv}', t1 == t2 and r1 == r2 and e1 == e2, {'steps': len(r1), 'end': e1})
    R = ref('actions', lv, seed, tmp)
    js = [R['start']] + [s['h'] for s in R['steps']]; jr = [s['reward'] for s in R['steps']]
    ok(f'2_transfer_L{lv}', js == t1 and jr == r1, {'steps': len(jr), 'obsHashEqual': js == t1, 'rewardEqual': jr == r1})

# 3: 행동 범위·단위 — 범위 밖 행동은 env가 [-1,1]로 클램프: 1.2와 1.0이 같은 결과
w = NodeWorker(1); w.reset(0, 777, 3); a = w.step([[0.0, 1.2]])[0]; w.close()
w = NodeWorker(1); w.reset(0, 777, 3); b = w.step([[0.0, 1.0]])[0]; info = w.info; w.close()
ok('3_action_clamp_units', sha(a['obs']) == sha(b['obs']) and a['reward'] == b['reward'], {'accelScale_m_s2': info['accelScale'], 'note': '종방향 1.0 = +7 m/s² 요청(페달 변환·한계는 env 내부)'})

# 4: 정규화 — JS 정규화 관측 vs Python에서 원시 관측에 같은 식 적용
J, layers = load_actor(CAND)
mean, std = np.array(J['obsNorm']['mean'], np.float32), np.array(J['obsNorm']['std'], np.float32)
wr, wn = NodeWorker(1, norm=None), NodeWorker(1, norm=CAND)
xr, _ = wr.reset(0, 2468, 3); xn, _ = wn.reset(0, 2468, 3); eq = True
for k in range(200):
    py = np.clip((xr.astype(np.float64) - mean.astype(np.float64)) / std.astype(np.float64), -5, 5).astype(np.float32)
    eq &= sha(py) == sha(xn)
    a = acts[k]; xr = wr.step([a])[0]['obs']; xn = wn.step([a])[0]['obs']
ok('4_normalization', eq, {'steps': 200})

# 5: 정책 순전파 — Python 정확 복제 vs JS JSPolicy(같은 관측), float32 행렬곱 오차
maxerr = 0.0; exact = True
wr.close(); wn.close()
w = NodeWorker(1, norm=CAND); x, _ = w.reset(0, 13579, 3)
for k in range(300):
    js = w.js_policy(CAND, 0); pe = forward_js_exact(layers, x); pf = forward_f32(layers, x)
    exact &= bool(np.array_equal(pe.astype(np.float64), js)); maxerr = max(maxerr, float(np.abs(pf - js).max()))
    r = w.step([pe])[0]; x = r['obs']
    if r['terminated'] or r['truncated']: x, _ = w.reset(0, 13580 + k, 3)
w.close()
ok('5_policy_forward', exact, {'jsExactReplica_bitEqual': exact, 'float32MatmulMaxAbsErr': maxerr})

# 5b·6: 전체 에피소드 — Python(정확 복제 정책)으로 브리지 주행 vs JS 단독 정책 주행 (행동·관측·종료 원인·종료 시각)
for lv, seed in [(3, 900003), (5, 900007), (2, 900011)]:
    R = ref('policy', lv, seed, CAND); w = NodeWorker(1, norm=CAND); x, _ = w.reset(0, seed, lv); same = True; n = 0
    while True:
        pe = forward_js_exact(layers, x); r = w.step([pe])[0]; s = R['steps'][n]; n += 1
        same &= bool(np.array_equal(pe.astype(np.float64), np.array(s['a']))) and sha(r['obs']) == s['h'] and r['reward'] == s['reward']
        x = r['obs']
        if r['terminated'] or r['truncated']: end = r['reason'] or ('truncated' if r['truncated'] else None); t = r['t']; break
    w.close(); E = R['steps'][-1]
    ok(f'6_episode_L{lv}', same and end == E['end'] and abs(t - E['t']) < 1e-9 and n == len(R['steps']) - 1, {'steps': n, 'end': end, 'jsEnd': E['end'], 't': t})
ok('6_timing', abs(info['decisionHz'] - 15) < 1e-9, {'dt': info['dt'], 'sub': info['sub'], 'decisionHz': info['decisionHz']})

# 7: 처리 속도 (무작위 행동, 자동 리셋 포함)
def bench(n_workers, epw, steps=300):
    ws = [NodeWorker(epw, norm=CAND) for _ in range(n_workers)]
    for w in ws:
        for i in range(epw): w.reset(i, 1000 + i, 3)
    t0 = time.time()
    for k in range(steps):
        for w in ws:
            rs = w.step(np.clip(rng.normal(0, 0.3, (epw, 2)), -1, 1))
            for i, r in enumerate(rs):
                if r['terminated'] or r['truncated']: w.reset(i, 2000 + k * 10 + i, 3)
    dt = time.time() - t0
    for w in ws: w.close()
    return n_workers * epw * steps / dt
th = {f'{a}x{b}': round(bench(a, b), 1) for a, b in [(1, 1), (1, 8), (2, 8), (4, 8)]}
js_inproc = json.loads(subprocess.run(['node', '-e', """
import('./src/rl/env.js').then(({DrivingEnv})=>{const e=new DrivingEnv();e.reset(1000,3);let n=0;const t0=Date.now();while(Date.now()-t0<5000){const r=e.step([0,0.1]);n++;if(r.done||r.truncated)e.reset(1000+n,3);}console.log(JSON.stringify({sps:n/((Date.now()-t0)/1000)}))})"""], cwd=REPO, capture_output=True, text=True).stdout)['sps']
ok('7_throughput', True, {'bridge_steps_per_s(workers x envs)': th, 'js_inprocess_single_env_steps_per_s': round(js_inproc, 1), 'note': '순차 워커 루프(동기). 비동기 병렬 시 증가 여지'})
os.remove(tmp)
json.dump({'checks': res, 'fails': fails}, open(OUT, 'w'), ensure_ascii=False, indent=1)
print('전부 통과' if not fails else f'{fails}개 실패'); sys.exit(1 if fails else 0)
