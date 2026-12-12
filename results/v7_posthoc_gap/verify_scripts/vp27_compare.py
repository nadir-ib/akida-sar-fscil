"""Compare verifier P2-7 numbers to calib.json / gap.json element by element (R-24). Usage: python3 vp27_compare.py [result.json]"""
import json, sys, os
D = os.path.dirname(os.path.abspath(__file__)); GD = os.path.dirname(D)
V = json.load(open(sys.argv[1] if len(sys.argv) > 1 else f'{D}/vp27_result.json'))
CAL = json.load(open(f'{GD}/calib.json')); G = json.load(open(f'{GD}/gap.json'))['P2_7']
n = mm = 0
def cmp(name, got, ref, tol):
    global n, mm
    n += 1; ok = abs(got - ref) <= tol; mm += (not ok)
    if not ok or name.startswith('SHOW'):
        print(('MATCH   ' if ok else 'MISMATCH'), name, got, ref)
for f in range(8):
    for cl in ('rule', 'ncm', 'ncm_cont'):
        v, c = V['calib'][str(f)][cl], CAL['folds'][str(f)][cl]
        cmp(f'f{f} {cl} b', v['b'], c['b'], 1e-6)
        cmp(f'f{f} {cl} mean_pseudo_HA', v['mean_pseudo_HA'], c['mean_pseudo_HA'], 1e-6)
        cmp(f'f{f} {cl} mean_pseudo_HA_b0', v['mean_pseudo_HA_b0'], c['mean_pseudo_HA_b0'], 1e-6)
        cmp(f'f{f} {cl} n_candidates', v['n_cand'], c['n_candidates'], 0)
        cmp(f'f{f} {cl} n_tied', v['n_tied'], c['n_tied_at_max'], 0)
for nm in ('chip', 'F_sw', 'ncm', 'ncm_cont'):
    for k in ('base', 'new', 'HA', 'base0', 'new0', 'HA0', 'maxHA', 'gap', 'gap0'):
        for f in range(8):
            l = V['levels'][str(f)][nm]
            got = l['maxHA'] - l['HA'] if k == 'gap' else l['maxHA'] - l['HA0'] if k == 'gap0' else l[k]
            cmp(f'f{f} {nm} {k}', got, G['levels'][nm][k]['per_fold'][f], 1e-9)
for c, d in G['contrasts'].items():
    for k, s in d.items():
        v = V['contrasts'][c][k]
        cmp(f'{c} {k} mean', v['mean'], s['mean'], 1e-9); cmp(f'{c} {k} lo', v['lo'], s['ci95'][0], 1e-9)
        cmp(f'{c} {k} hi', v['hi'], s['ci95'][1], 1e-9); cmp(f'{c} {k} neg', v['neg'], s['n_neg'], 0); cmp(f'{c} {k} pos', v['pos'], s['n_pos'], 0)
print(f'compared {n} numbers, mismatches {mm}')
