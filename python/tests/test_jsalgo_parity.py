"""기존 JS 학습 연산 ↔ PyTorch 재현 비교 (단위 테스트, 저장하지 않는 무작위 망·합성 데이터).
  JS 기준값: node scripts/oss/js-algo-dump.mjs <json>  (bcFit 1스텝 → aux mse → aux kl(같은 optAux) → PPO 1미니배치)
  PyTorch: 같은 초기 가중치에서 같은 순서·같은 옵티마이저 공유 구조로 계산해 단계별 Actor 가중치·logσ 비교
  추가: torch.optim.Adam(변수별 step)을 쓰면 공유 옵티마이저 단계에서 얼마나 달라지는지도 측정"""
import base64, json, os, subprocess, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from vfsd.bridge import REPO
from vfsd import jsalgo as J
torch.set_num_threads(1)
tmp = os.path.join(REPO, 'reports', 'oss_upgrade', 'smoke', '_jsalgo.json')
subprocess.run(['node', 'scripts/oss/js-algo-dump.mjs', tmp], cwd=REPO, check=True, capture_output=True)
D = json.load(open(tmp)); os.remove(tmp)
f32 = lambda s: torch.from_numpy(np.frombuffer(base64.b64decode(s), dtype=np.float32).copy())
N, OBS = D['N'], 135
X, Ac, Mu, MuR = f32(D['data']['obs']).view(N, OBS), f32(D['data']['act']).view(N, 2), f32(D['data']['mu']).view(N, 2), f32(D['data']['muRef']).view(N, 2)
LP0, ADV = f32(D['data']['logp']), f32(D['data']['adv'])

def build(step):
    lay = [f32(l['d']).view(*l['shape']) for l in step['layers']]
    lins = [torch.nn.Linear(lay[i].shape[0], lay[i].shape[1]) for i in range(0, len(lay), 2)]
    with torch.no_grad():
        for k, lin in enumerate(lins):
            lin.weight.copy_(lay[2 * k].T); lin.bias.copy_(lay[2 * k + 1])
    actor = torch.nn.Sequential(lins[0], torch.nn.Tanh(), lins[1], torch.nn.Tanh(), lins[2])
    return actor, torch.nn.Parameter(torch.tensor(step['logStd'], dtype=torch.float32))

def flat(actor, ls):
    return np.concatenate([p.detach().numpy().ravel() for p in actor.parameters()] + [ls.detach().numpy().ravel()])

def js_flat(step):
    # TF.js 커널 [in,out] → torch weight [out,in]: 같은 순서로 펴기 위해 전치
    lay = [f32(l['d']).view(*l['shape']) for l in step['layers']]; parts = []
    for i in range(0, len(lay), 2):
        parts += [lay[i].T.contiguous().numpy().ravel(), lay[i + 1].numpy().ravel()]
    return np.concatenate(parts + [np.array(step['logStd'], dtype=np.float32)])

def run(adam_kind):
    actor, ls = build(D['steps'][0]); P = list(actor.parameters())
    mk = (lambda lr: J.TFJSAdam(lr)) if adam_kind == 'tfjs' else (lambda lr: TorchAdamShim(lr))
    optBC, optAux, optA = mk(5e-4), mk(3e-4), mk(1e-4); out = []
    J.clip_apply(optBC, P, J.bc_loss(actor, X, Ac), 1.0); out.append(flat(actor, ls))
    J.clip_apply(optAux, P, J.aux_mse_loss(actor, X, Mu), 0.5); out.append(flat(actor, ls))
    J.clip_apply(optAux, P + [ls], J.aux_kl_loss(actor, ls, X, Mu, [-1.6, -1.6]), 0.5); out.append(flat(actor, ls))
    J.clip_apply(optA, P + [ls], J.ppo_actor_loss(actor, ls, X, Ac, LP0, ADV, MuR, clip=0.2, kl_beta=0.1, log_std_ref=-1.6), 0.5)
    with torch.no_grad(): ls.clamp_(min=-2.5)
    out.append(flat(actor, ls)); return out

class TorchAdamShim:
    """torch.optim.Adam(변수별 step, eps 1e-7) — 비교용"""
    def __init__(self, lr): self.lr, self.opt, self.params = lr, None, []
    def apply(self, pg):
        ps = [p for p, _ in pg]
        if self.opt is None: self.opt = torch.optim.Adam(ps, lr=self.lr, eps=1e-7); self.params = ps
        for p in ps:
            if all(p is not q for q in self.params): self.opt.add_param_group({'params': [p]}); self.params.append(p)
        for p in self.params: p.grad = None
        for p, g in pg: p.grad = g.clone()
        self.opt.step()

res = {}
for kind in ['tfjs', 'torch']:
    outs = run(kind); res[kind] = {}
    for st, w in zip(D['steps'][1:], outs):
        ref = js_flat(st); d = np.abs(w - ref); res[kind][st['name']] = {'maxAbsDiff': float(d.max()), 'maxRelToUpdate': float(d.max() / (np.abs(ref - js_flat(D['steps'][0])).max() + 1e-12))}
print(json.dumps(res, indent=1))
ok = all(v['maxAbsDiff'] < 1e-5 for v in res['tfjs'].values())
json.dump({'pass': ok, 'tolerance': 1e-5, 'result': res, 'note': 'maxRelToUpdate = 최대 오차 / 초기 대비 최대 가중치 이동량'}, open(os.path.join(REPO, 'reports', 'oss_upgrade', 'smoke', 'jsalgo_parity.json'), 'w'), indent=1)
print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
