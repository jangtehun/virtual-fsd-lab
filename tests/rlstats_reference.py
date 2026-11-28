# 개발 PC 전용: rliable(Python)로 같은 입력의 기준 결과를 계산 → tests/fixtures/rlstats-rliable.json
#   python -I tests/rlstats_reference.py   (pip install rliable 필요. 브라우저·Pages와 무관)
import json, numpy as np
from rliable import library as rly, metrics
inp = json.load(open('tests/fixtures/rlstats-input.json'))
A, B, taus = np.array(inp['A']), np.array(inp['B']), np.array(inp['taus'])
iqm = lambda x: np.array([metrics.aggregate_iqm(x)])
_, ci = rly.get_interval_estimates({'A': A}, iqm, reps=50000, random_state=np.random.RandomState(3))
_, ci_poi = rly.get_interval_estimates({'AB': [A, B]}, lambda x, y: np.array([metrics.probability_of_improvement(x, y)]), reps=20000, random_state=np.random.RandomState(3))
prof, _ = rly.create_performance_profile({'A': A}, taus, reps=10)
out = dict(iqmA=float(metrics.aggregate_iqm(A)), iqmB=float(metrics.aggregate_iqm(B)), meanA=float(metrics.aggregate_mean(A)), medianA=float(metrics.aggregate_median(A)),
           poi=float(metrics.probability_of_improvement(A, B)), profileA=[float(v) for v in prof['A']], ciIqmA=[float(ci['A'][0][0]), float(ci['A'][1][0])], ciPoi=[float(ci_poi['AB'][0][0]), float(ci_poi['AB'][1][0])])
json.dump(out, open('tests/fixtures/rlstats-rliable.json', 'w'), indent=1); print(out)
