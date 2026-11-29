"""Node 환경 서버(scripts/bridge/env-server.mjs)와 줄 단위 JSON으로 통신하는 워커."""
import base64, json, os, subprocess
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SERVER = os.path.join(REPO, 'scripts', 'bridge', 'env-server.mjs')


def _f32(s):
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).copy()


class NodeWorker:
    """한 Node 프로세스 = 환경 n개. step은 n개를 한 번에 진행한다(왕복 1회)."""

    def __init__(self, n=1, norm='public/models/ppo-l3-candidate.json', priv=False, env_opts=None):
        self.p = subprocess.Popen(['node', SERVER], cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.n, self.priv = n, priv
        r = self._rpc({'cmd': 'make', 'n': n, 'norm': norm, 'priv': priv, 'envOpts': env_opts or {}})
        assert r.get('ok'), r
        self.info = self._rpc({'cmd': 'info'})

    def _rpc(self, msg):
        self.p.stdin.write(json.dumps(msg) + '\n'); self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError('env-server 종료')
        r = json.loads(line)
        if 'error' in r:
            raise RuntimeError(r['error'])
        return r

    def reset(self, i, seed, level):
        r = self._rpc({'cmd': 'reset', 'i': int(i), 'seed': int(seed), 'level': int(level)})
        return _f32(r['obs']), (_f32(r['priv']) if self.priv else None)

    def step(self, actions):
        # 행동은 float64 JSON 숫자로 전달 → JS double. 범위 클램프는 env 내부(기존과 동일)
        r = self._rpc({'cmd': 'step', 'actions': [[float(a[0]), float(a[1])] for a in actions]})['r']
        return [dict(obs=_f32(x['obs']), reward=x['reward'], terminated=x['terminated'], truncated=x['truncated'],
                     reason=x['reason'], t=x['t'], priv=(_f32(x['priv']) if self.priv else None)) for x in r]

    # 파이프라인용: 여러 워커에 먼저 보내고 나중에 받는다(워커 프로세스가 병렬로 계산)
    def step_send(self, actions):
        self.p.stdin.write(json.dumps({'cmd': 'step', 'actions': [[float(a[0]), float(a[1])] for a in actions]}) + '\n'); self.p.stdin.flush()

    def step_recv(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError('env-server 종료')
        r = json.loads(line)
        if 'error' in r:
            raise RuntimeError(r['error'])
        return [dict(obs=_f32(x['obs']), reward=x['reward'], terminated=x['terminated'], truncated=x['truncated'],
                     reason=x['reason'], t=x['t'], priv=(_f32(x['priv']) if self.priv else None)) for x in r['r']]

    def js_policy(self, file, i=0):
        return np.array(self._rpc({'cmd': 'policy', 'file': file, 'i': int(i)})['mu'])

    def close(self):
        try:
            self._rpc({'cmd': 'close'})
        except Exception:
            pass
        self.p.wait(timeout=5)
