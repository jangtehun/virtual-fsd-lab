"""Python → 웹(JS) 모델 내보내기 왕복 검증 (학습 없음): PyTorch MLP(L3 후보 가중치 이식 + 작은 교란) → 기존 JSON 형식 저장 → JS policyFromJSON 순전파와 비교"""
import json, os, subprocess, sys, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from vfsd.bridge import REPO
from vfsd.policy_io import load_actor, save_actor_json, layers_from_torch_mlp, forward_js_exact
J, layers = load_actor('public/models/ppo-l3-candidate.json')
lins = [torch.nn.Linear(W.shape[0], W.shape[1]) for W, _, _ in layers]
with torch.no_grad():
    for lin, (W, b, _) in zip(lins, layers): lin.weight.copy_(torch.from_numpy(W.T.copy()) + 1e-3); lin.bias.copy_(torch.from_numpy(b.copy()))
out = os.path.join(tempfile.mkdtemp(), 'exported.json')
L2 = layers_from_torch_mlp(lins, ['tanh', 'tanh', None])
save_actor_json(out, L2, J['logStd'], J['obsNorm'], {'note': 'roundtrip test'})
try:
    save_actor_json(os.path.join(tempfile.mkdtemp(), 'ppo-champion.json'), L2, J['logStd'], J['obsNorm']); guard = False
except ValueError:
    guard = True
rng = np.random.default_rng(0); X = rng.uniform(-3, 3, (200, 135)).astype(np.float32)
xf = os.path.join(os.path.dirname(out), 'x.json'); json.dump(X.tolist(), open(xf, 'w'))
js = json.loads(subprocess.run(['node', '-e', f"""
import('./src/rl/ppo.js').then(({{policyFromJSON}})=>{{const fs=require('fs');const pi=policyFromJSON(JSON.parse(fs.readFileSync('{out}','utf8')));
const X=JSON.parse(fs.readFileSync('{xf}','utf8')); console.log(JSON.stringify(X.map(x=>Array.from(pi.forward(Float32Array.from(x))))));}})"""], cwd=REPO, capture_output=True, text=True, check=True).stdout)
js = np.array(js); exact = np.array([forward_js_exact(L2, x) for x in X]).astype(np.float64)
with torch.no_grad():
    h = torch.from_numpy(X)
    for i, lin in enumerate(lins): h = lin(h); h = torch.tanh(h) if i < 2 else h
tor = h.numpy()
r = {'jsEqualsPythonExactReplica': bool(np.array_equal(js, exact)), 'torchVsJsMaxAbsDiff': float(np.abs(tor - js).max()), 'officialFileGuard': guard}
print(json.dumps(r)); ok = r['jsEqualsPythonExactReplica'] and r['torchVsJsMaxAbsDiff'] < 1e-5 and guard
json.dump({'pass': ok, **r}, open(os.path.join(REPO, 'reports', 'oss_upgrade', 'smoke', 'export_roundtrip.json'), 'w'), indent=1)
print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
