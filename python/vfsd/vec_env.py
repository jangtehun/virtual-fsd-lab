"""SB3 VecEnv: Node 워커 여러 개 × 워커당 환경 여러 개. 자동 리셋 시 terminal_observation을 info에 담는다(SB3 규약)."""
import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env.base_vec_env import VecEnv
from .bridge import NodeWorker
from .seeds import TrainSeedSampler


class VFSDVecEnv(VecEnv):
    def __init__(self, n_workers=2, envs_per_worker=4, levels=(3,), seed=0, norm='public/models/ppo-l3-candidate.json'):
        self.workers = [NodeWorker(envs_per_worker, norm=norm) for _ in range(n_workers)]
        self.epw, self.levels = envs_per_worker, list(levels)
        self.rng = np.random.default_rng(seed)
        self.sampler = TrainSeedSampler(self.rng)
        n = n_workers * envs_per_worker
        info = self.workers[0].info
        obs_space = gym.spaces.Box(-np.inf, np.inf, (info['obsN'],), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (info['actN'],), np.float32)
        super().__init__(n, obs_space, act_space)
        self._actions = None
        self.episode_log = []   # (seed, level, reason, length, return)
        self._ep = [None] * n

    def _reset_one(self, k):
        w, i = divmod(k, self.epw)
        seed, level = self.sampler(), int(self.rng.choice(self.levels))
        o, _ = self.workers[w].reset(i, seed, level)
        self._ep[k] = dict(seed=seed, level=level, len=0, ret=0.0)
        return o

    def reset(self):
        return np.stack([self._reset_one(k) for k in range(self.num_envs)])

    def step_async(self, actions):
        self._actions = np.asarray(actions)

    def step_wait(self):
        obs, rews, dones, infos = [], [], [], []
        for w, wk in enumerate(self.workers):
            wk.step_send(self._actions[w * self.epw:(w + 1) * self.epw])
        allres = [wk.step_recv() for wk in self.workers]
        for w, res in enumerate(allres):
            for i, r in enumerate(res):
                k = w * self.epw + i
                ep = self._ep[k]; ep['len'] += 1; ep['ret'] += r['reward']
                done = r['terminated'] or r['truncated']
                info = {'reason': r['reason']}
                o = r['obs']
                if done:
                    info['terminal_observation'] = o
                    info['TimeLimit.truncated'] = bool(r['truncated'] and not r['terminated'])
                    info['episode'] = {'r': ep['ret'], 'l': ep['len']}
                    self.episode_log.append((ep['seed'], ep['level'], r['reason'], ep['len'], ep['ret']))
                    o = self._reset_one(k)
                obs.append(o); rews.append(r['reward']); dones.append(done); infos.append(info)
        return np.stack(obs), np.array(rews, dtype=np.float32), np.array(dones), infos

    def close(self):
        for w in self.workers:
            w.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *a, indices=None, **k):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed); self.sampler = TrainSeedSampler(self.rng)
        return [seed] * self.num_envs
