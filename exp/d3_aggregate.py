"""F2.2 D3 karari (PLAN_V3 §3.1): aday, ref'e (C10: NPC10 W30) gore K=5 step'te Acc(all)'i 3/3 dev bolmesinde ve
ortalamada >= +0.5 puan artirmali VE yeni-sinif dogrulugunu (ortalama) artirmali. Gecenler arasindan Acc(all) en yuksek."""
import json, glob, numpy as np
E = 'docs/paper/evidence/exploratory_v6/d3'
def get(cfg, s, K, calib=False):
    d = json.load(open(f'{E}/{cfg}_s{s}.json')); rs = [r for r in d['runs'] if r['K'] == K and r['mode'] == 'step']
    f = lambda r: r['chip']['calib_final'] if calib else r['chip']['final']
    return (np.mean([f(r)['all']['tie_random'] for r in rs]), np.mean([f(r)['novel']['tie_random'] for r in rs]),
            np.mean([f(r)['base']['tie_random'] for r in rs]), np.mean([r['chip']['before']['base']['tie_random'] for r in rs]))
cands = [('rule', 0), ('wv', 0), ('rulewv', 0), ('aug', 0), ('augwv', 0), ('ref', 1), ('rule', 1), ('wv', 1), ('rulewv', 1)]
out = {}
for K in (1, 5, 10):
    ref = {s: get('ref', s, K) for s in (0, 1, 2)}
    out[f'K{K}'] = {'ref': {m: float(100 * np.mean([ref[s][i] for s in ref])) for i, m in enumerate(('all', 'novel', 'base', 'closed'))}}
    for cfg, cal in cands:
        v = {s: get(cfg, s, K, bool(cal)) for s in (0, 1, 2)}
        da = [100 * (v[s][0] - ref[s][0]) for s in v]; dn = [100 * (v[s][1] - ref[s][1]) for s in v]
        name = cfg + ('+calib' if cal else '')
        out[f'K{K}'][name] = dict(all=float(100 * np.mean([v[s][0] for s in v])), novel=float(100 * np.mean([v[s][1] for s in v])),
                                 base=float(100 * np.mean([v[s][2] for s in v])), d_all=da, d_novel=dn,
                                 passes=bool(all(x > 0 for x in da) and np.mean(da) >= 0.5 and np.mean(dn) > 0))
p5 = {k: v for k, v in out['K5'].items() if k != 'ref' and v['passes']}
out['D3_choice'] = max(p5, key=lambda k: p5[k]['all']) if p5 else None
json.dump(out, open(f'{E}/summary.json', 'w'), indent=1)
for K in ('K1', 'K5', 'K10'):
    r = out[K]['ref']; print(f"{K} ref all {r['all']:.1f} yeni {r['novel']:.1f} taban {r['base']:.1f} kapali {r['closed']:.1f}")
    for k, v in out[K].items():
        if k != 'ref': print(f"   {k:14s} all {v['all']:5.1f} yeni {v['novel']:5.1f} taban {v['base']:5.1f} dAll {np.round(v['d_all'],1)} {'GECER' if v['passes'] else ''}")
print('D3 secimi (K5):', out['D3_choice'])
