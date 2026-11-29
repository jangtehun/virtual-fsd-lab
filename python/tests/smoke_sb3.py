"""SB3 PPO(MLP) · SB3-Contrib RecurrentPPO(LSTM) 연결 검증 — 소규모(수천 스텝)만, 본 학습 아님. 결과: reports/oss_upgrade/smoke/sb3.json
  A 기존 L3 후보 가중치 → SB3 MlpPolicy 이식(출력 일치)  B LSTM 은닉·셀 상태가 episode_start에서 초기화되는지
  C 소규모 학습 동작·처리량(PPO-MLP vs RecurrentPPO)  D 체크포인트 저장/재개 = 중단 없는 학습과 비트 동일(옵티마이저·전역 스텝·RNG·환경 시드 표본기 포함)"""
import json, os, pickle, random, sys, tempfile, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from vfsd.bridge import REPO, NodeWorker
from vfsd.vec_env import VFSDVecEnv
from vfsd.policy_io import load_actor, forward_f32
torch.set_num_threads(1)
OUT = os.path.join(REPO, 'reports', 'oss_upgrade', 'smoke', 'sb3.json'); CAND = 'public/models/ppo-l3-candidate.json'
res, fails = {}, 0
def ok(k, c, d):
    global fails
    res[k] = {'pass': bool(c), 'detail': d}; print(('PASS ' if c else 'FAIL ') + k + ' ' + json.dumps(d, ensure_ascii=False)[:400])
    if not c: fails += 1
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

# ---- A. 웜스타트 이식
J, layers = load_actor(CAND)
def mlp_model(env, seed):
    m = PPO('MlpPolicy', env, n_steps=128, batch_size=256, n_epochs=2, learning_rate=1e-4, seed=seed, verbose=0, device='cpu',
            policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=torch.nn.Tanh, log_std_init=-1.6, ortho_init=False))
    pn, an = m.policy.mlp_extractor.policy_net, m.policy.action_net
    with torch.no_grad():
        for lin, (W, b, _) in zip([pn[0], pn[2], an], layers):
            lin.weight.copy_(torch.from_numpy(W.T.copy())); lin.bias.copy_(torch.from_numpy(b.copy()))
        m.policy.log_std.copy_(torch.tensor(J['logStd'], dtype=torch.float32))
    return m
env = VFSDVecEnv(n_workers=2, envs_per_worker=4, levels=(3,), seed=1)
seed_all(1); m = mlp_model(env, 1)
w = NodeWorker(1, norm=CAND); x, _ = w.reset(0, 24680, 3); maxd = 0.0
for k in range(300):
    a_sb3, _ = m.predict(x, deterministic=True); a_np = forward_f32(layers, x)
    maxd = max(maxd, float(np.abs(np.clip(a_np, -1, 1) - a_sb3).max()))
    r = w.step([a_np])[0]; x = r['obs']
    if r['terminated'] or r['truncated']: x, _ = w.reset(0, 24681 + k, 3)
w.close()
ok('A_warmstart_mlp', maxd < 1e-5, {'maxAbsDiff_vs_candidate(clipped to action space)': maxd, 'note': 'SB3 predict는 행동 공간 [-1,1]로 클립 — env도 같은 클램프'})

# ---- B. LSTM 상태 초기화
seed_all(2); rm = RecurrentPPO('MlpLstmPolicy', env, n_steps=64, batch_size=256, n_epochs=1, seed=2, verbose=0, device='cpu', policy_kwargs=dict(lstm_hidden_size=64, net_arch=dict(pi=[64], vf=[64])))
obs = env.reset(); st = None; starts = np.ones(env.num_envs, dtype=bool)
a0, st0 = rm.predict(obs, state=None, episode_start=starts, deterministic=True)
for _ in range(5):
    a, st = rm.predict(obs, state=st0 if _ == 0 else st, episode_start=np.zeros(env.num_envs, dtype=bool), deterministic=True)
nonzero = float(np.abs(st[0]).sum())
a1, st1 = rm.predict(obs, state=st, episode_start=starts, deterministic=True)   # 같은 관측 + episode_start=True → 상태가 0으로 초기화돼 a0와 같아야 함
ok('B_lstm_state_reset', np.array_equal(a0, a1) and np.array_equal(st0[0], st1[0]) and nonzero > 0, {'hiddenNormAfter5Steps': nonzero, 'resetReproducesFirstAction': bool(np.array_equal(a0, a1))})

# ---- C. 소규모 학습 동작·처리량
def timed_learn(model, steps):
    t0 = time.time(); model.learn(steps, reset_num_timesteps=False); return steps / (time.time() - t0)
seed_all(3); m = mlp_model(env, 3); sps_mlp = timed_learn(m, 2048)
seed_all(3); rm = RecurrentPPO('MlpLstmPolicy', env, n_steps=128, batch_size=256, n_epochs=2, learning_rate=1e-4, seed=3, verbose=0, device='cpu', policy_kwargs=dict(lstm_hidden_size=64, net_arch=dict(pi=[64], vf=[64]), activation_fn=torch.nn.Tanh, log_std_init=-1.6))
sps_lstm = timed_learn(rm, 2048)
ep = env.episode_log[-20:]
ok('C_small_training', np.isfinite(sps_mlp) and np.isfinite(sps_lstm), {'ppo_mlp_steps_per_s(incl. updates, 8 envs)': round(sps_mlp, 1), 'recurrent_ppo_steps_per_s': round(sps_lstm, 1), 'episodes': len(env.episode_log), 'trainSeedsUsedAllInTrainRange': all(1 <= s <= 800000 and not (500000 <= s <= 500019) for s, *_ in env.episode_log), 'recentReasons': [e[2] for e in ep]})
env.close()

# ---- D. 저장/재개 = 중단 없는 학습 (RecurrentPPO, 2 업데이트)
def make_rppo(env, seed):
    seed_all(seed)
    return RecurrentPPO('MlpLstmPolicy', env, n_steps=64, batch_size=128, n_epochs=2, learning_rate=1e-4, seed=seed, verbose=0, device='cpu', policy_kwargs=dict(lstm_hidden_size=32, net_arch=dict(pi=[32], vf=[32])))
def params(m): return torch.cat([p.detach().flatten() for p in m.policy.parameters()]).numpy()
U = 64 * 4   # 1 업데이트 = n_steps × num_envs
e1 = VFSDVecEnv(n_workers=1, envs_per_worker=4, levels=(3,), seed=11); mA = make_rppo(e1, 11); mA.learn(2 * U); pA = params(mA); e1.close()
d = tempfile.mkdtemp()
e2 = VFSDVecEnv(n_workers=1, envs_per_worker=4, levels=(3,), seed=11); mB = make_rppo(e2, 11); mB.learn(U)
# 체크포인트: 모델(정책·옵티마이저·num_timesteps) + 마지막 관측·LSTM 상태·episode_start + RNG(python·numpy·torch·환경 시드 표본기) + 진행 중 에피소드 상태
mB.save(os.path.join(d, 'ckpt.zip'))
state = {'py': random.getstate(), 'np': np.random.get_state(), 'torch': torch.get_rng_state(), 'env_rng': e2.rng.bit_generator.state, 'last_obs': mB._last_obs, 'last_lstm': mB._last_lstm_states, 'last_ep_start': mB._last_episode_starts, 'num_timesteps': mB.num_timesteps}
pickle.dump(state, open(os.path.join(d, 'rng.pkl'), 'wb'))
# 재개: 같은 env 프로세스를 이어 쓴다(시뮬레이터 내부 상태는 직렬화 대상이 아님 → 실제 장기 학습은 업데이트 경계에서 에피소드 단위로 재개하도록 설계, architecture.md)
mC = RecurrentPPO.load(os.path.join(d, 'ckpt.zip'), env=e2, device='cpu'); S = pickle.load(open(os.path.join(d, 'rng.pkl'), 'rb'))
random.setstate(S['py']); np.random.set_state(S['np']); torch.set_rng_state(S['torch']); e2.rng.bit_generator.state = S['env_rng']
mC._last_obs, mC._last_lstm_states, mC._last_episode_starts = S['last_obs'], S['last_lstm'], S['last_ep_start']
mC.learn(U, reset_num_timesteps=False); pC = params(mC); e2.close()
ok('D_checkpoint_resume', np.array_equal(pA, pC) and mC.num_timesteps == 2 * U, {'bitIdenticalToUninterrupted': bool(np.array_equal(pA, pC)), 'maxAbsDiff': float(np.abs(pA - pC).max()), 'num_timesteps': int(mC.num_timesteps)})
json.dump({'checks': res, 'fails': fails, 'versions': {'torch': torch.__version__, 'sb3': __import__('stable_baselines3').__version__, 'sb3_contrib': __import__('sb3_contrib').__version__, 'numpy': np.__version__}}, open(OUT, 'w'), ensure_ascii=False, indent=1)
print('전부 통과' if not fails else f'{fails}개 실패'); sys.exit(1 if fails else 0)
