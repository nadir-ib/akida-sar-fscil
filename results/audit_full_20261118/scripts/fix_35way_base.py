"""Editor 1 fix script (council audit 18 Nov 2026, finding F-03 (i)).
35-way base accuracy (the right end of each learner's base-new curve, Section 3.7 of the manuscript) for chip arm F
and binary NCM (augmented shots) at K = 5, single incremental session, 30 deg test set, exact tie credit among the
35 base columns, from the saved score matrices runs_v7/EOC_f*/arms/F_scores.npz (r{rep}_K5_acq) and
runs_v7/EOC_f*/host/host_aug_scores.npz (ncm__r{rep}_K5_acq); labels runs_v7/EOC_f*/feat/f_clite.npz yte (base < 35).
Compared with Table 5, session 0 (five-session sequence). Statistics: exp/v7_common.py corrected_t (read-only import).
Output: fix_35way_base_output.txt next to this script."""
import sys, numpy as np
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/exp')
import v7_common as V
ROOT = '/home/umut/DEV/Radar-Classification/runs_v7'; NB = 35


def acc35(S, y):
    S = np.asarray(S, np.float64); b = y < NB; Sb = S[b, :NB]; yb = y[b]
    mx = Sb.max(1); k = (Sb == mx[:, None]).sum(1); ok = Sb[np.arange(len(yb)), yb] == mx
    return 100 * np.where(ok, 1.0 / k, 0.0).mean()


Fm, Nm = [], []
for f in range(8):
    y = np.load(f'{ROOT}/EOC_f{f}/feat/f_clite.npz')['yte']
    zf = np.load(f'{ROOT}/EOC_f{f}/arms/F_scores.npz'); zh = np.load(f'{ROOT}/EOC_f{f}/host/host_aug_scores.npz')
    reps = sorted(int(k[1:].split('_')[0]) for k in zf.keys() if k.endswith('_K5_acq'))
    Fm.append(np.mean([acc35(zf[f'r{r}_K5_acq'], y) for r in reps]))
    Nm.append(np.mean([acc35(zh[f'ncm__r{r}_K5_acq'], y) for r in reps]))
Fm, Nm = np.array(Fm), np.array(Nm); d = Fm - Nm
r = V.corrected_t(d); tc = V.tcrit(V.C['LEVEL'], 7)
txt = (f'per-fold F   {np.round(Fm, 2).tolist()}\nper-fold NCM {np.round(Nm, 2).tolist()}\n'
       f'35-way base accuracy, K5 step: F {Fm.mean():.2f}  NCM {Nm.mean():.2f}  F-NCM {r["mean"]:+.4f} '
       f'[{r["mean"] - tc * r["se"]:+.4f}, {r["mean"] + tc * r["se"]:+.4f}]  folds negative {int((d < 0).sum())}/8')
print(txt); open(__file__.replace('.py', '_output.txt'), 'w').write(txt + '\n')
