"""FROZEN_PROTOCOL_V6_PRE (md5 1a1f5c37) toplama: bolme duzeyi ortalamalar, esli farklar O-R, V-R, O-V, t(4) GA, isaret."""
import json, numpy as np
from scipy import stats
E_ = 'docs/paper/evidence/v6pre'; S = (5, 6, 7, 8, 9); ARMS = ('R', 'O', 'V')
def cell(arm, s):
    d = json.load(open(f'{E_}/{arm}_s{s}.json')); out = {}
    for r in d['runs']:
        k = f"K{r['K']}_{r['mode']}"; f = r['chip']['final']; n = r['ncm']['final']
        for name, v in (('closed', r['chip']['before']['base']['tie_random']), ('all', f['all']['tie_random']), ('base', f['base']['tie_random']),
                        ('novel', f['novel']['tie_random']), ('HA', f['HA']), ('ncm_all', n['all']['tie_random']), ('ncm_novel', n['novel']['tie_random'])):
            out.setdefault((k, name), []).append(v)
    return {k: float(np.mean(v)) for k, v in out.items()}, d['W']
C = {a: {s: cell(a, s) for s in S} for a in ARMS}
keys = sorted(C['R'][5][0])
res = {'protocol': 'FROZEN_PROTOCOL_V6_PRE md5 1a1f5c37', 'W_vendor': {s: C['V'][s][1] for s in S}, 'means': {}, 'diffs': {}}
for k in keys:
    case, met = k
    res['means'].setdefault(case, {})[met] = {a: float(np.mean([C[a][s][0][k] for s in S])) for a in ARMS}
    for x, y in (('O', 'R'), ('V', 'R'), ('O', 'V')):
        d = np.array([C[x][s][0][k] - C[y][s][0][k] for s in S]) * 100
        h = stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(5)
        res['diffs'].setdefault(case, {}).setdefault(met, {})[f'{x}-{y}'] = dict(mean=float(d.mean()), ci=[float(d.mean() - h), float(d.mean() + h)], pos=int((d > 0).sum()))
json.dump(res, open(f'{E_}/summary.json', 'w'), indent=1)
for case in res['means']:
    print(case)
    for met in ('closed', 'all', 'base', 'novel', 'HA', 'ncm_all'):
        m = res['means'][case][met]; dd = res['diffs'][case][met]
        print(f"  {met:8s} R {100*m['R']:5.1f} O {100*m['O']:5.1f} V {100*m['V']:5.1f} | " + ' '.join(f"{p} {v['mean']:+5.1f} [{v['ci'][0]:+.1f},{v['ci'][1]:+.1f}] {v['pos']}/5" for p, v in dd.items()))
