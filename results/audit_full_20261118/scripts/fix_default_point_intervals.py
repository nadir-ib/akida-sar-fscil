"""Editor 1 fix script (council audit 18 Nov 2026, findings A-04 and F-04/A-01).
Default-point differences chip arm F minus host NCM (binary, augmented shots), last session, single-session case,
30 deg test set, exact tie credit, at K = 5 and K = 10, for base, new and overall accuracy; plus the base-session
(session 0, 35-way) accuracy of the five-session sequence (K = 5).
Reads the raw run files runs_v7/EOC_f*/arms/F.json and runs_v7/EOC_f*/host/host_aug.json (shot_mode 'acq').
Statistics: the project's own corrected t (exp/v7_common.py corrected_t, tcrit; rho0 = 0.125, df = 7), imported read-only.
Interval = mean +/- t_{0.975,7} * se. Output: fix_default_point_intervals_output.txt next to this script."""
import json, sys, numpy as np
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/exp')
import v7_common as V  # read-only import

ROOT = '/home/umut/DEV/Radar-Classification/runs_v7'


def fold_means(path, K, mode, ro, metric, session=-1):
    J = json.load(open(path))
    vals = [r['sessions'][session]['test30'][ro][metric]['exp'] for r in J['runs']
            if r['K'] == K and r['mode'] == mode and r.get('shot_mode', 'acq') == 'acq']
    return float(np.mean(vals)) * 100, len(vals)


def per_fold(arm_or_head, K, mode, metric, session=-1):
    out, ns = [], []
    for f in range(8):
        if arm_or_head == 'F':
            m, n = fold_means(f'{ROOT}/EOC_f{f}/arms/F.json', K, mode, 'seen', metric, session)
        else:
            m, n = fold_means(f'{ROOT}/EOC_f{f}/host/host_aug.json', K, mode, arm_or_head, metric, session)
        out.append(m); ns.append(n)
    return np.array(out), ns


tc = V.tcrit(V.C['LEVEL'], 7)
lines = [f'rho0 = {V.C["RHO0"]}, t crit (0.975, 7 df) = {tc:.4f}', '']
for K in (5, 10):
    for metric in ('base', 'new', 'all'):
        F, nF = per_fold('F', K, 'step', metric)
        N, nN = per_fold('ncm', K, 'step', metric)
        d = F - N
        r = V.corrected_t(d)
        lo, hi = r['mean'] - tc * r['se'], r['mean'] + tc * r['se']
        lines.append(f'K={K:2d} {metric:4s}  F {F.mean():6.2f}  NCM {N.mean():6.2f}  F-NCM {r["mean"]:+.4f} '
                     f'[{lo:+.4f}, {hi:+.4f}]  folds negative {int((d < 0).sum())}/8  repeats/fold F {set(nF)} NCM {set(nN)}')
# base session of the five-session sequence (35-way base accuracy)
F, _ = per_fold('F', 5, 'seq', 'all', session=0)
N, _ = per_fold('ncm', 5, 'seq', 'all', session=0)
d = F - N; r = V.corrected_t(d); lo, hi = r['mean'] - tc * r['se'], r['mean'] + tc * r['se']
lines.append('')
lines.append(f'K=5 seq session 0 (35-way, all = base)  F {F.mean():6.2f}  NCM {N.mean():6.2f}  F-NCM {r["mean"]:+.4f} '
             f'[{lo:+.4f}, {hi:+.4f}]  folds negative {int((d < 0).sum())}/8')
txt = '\n'.join(lines)
print(txt)
open(__file__.replace('.py', '_output.txt'), 'w').write(txt + '\n')
