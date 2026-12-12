"""ADDENDUM V7-J analysis: quantities 1-4 of docs/paper/evidence/v7_addendum/ADDENDUM_V7_joint.md.

Exploratory, descriptive; label "oracle features, not FSCIL, exploratory". K = 5, acquisition shots, final step session,
test_30 only (test_45 is a placeholder and never read), seen readout with exact tie credit, from the saved score matrices.
Statistics reuse the frozen helpers of exp/v7_aggregate.py (Fieller set, corrected CI, bias curve, tie credit).
Written after slice 0 ran and before any addendum accuracy was looked at.
Run: python exp/addendum_joint/analyze.py   ->  docs/paper/evidence/v7_addendum/joint_result.json
"""
import os, sys, json, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import v7_common as vc
import v7_aggregate as ag

C = vc.C; R0 = f'{vc.REPO}/runs_v7_addendum/joint'; NB, NN = C['N_BASE'], C['N_NEW']; CH = 100.0 / (NB + NN)
OUT = f'{vc.REPO}/docs/paper/evidence/v7_addendum/joint_result.json'
ARMS = {'F': 'arms/F_scores.npz', 'F_sw': 'arms/F_sw_scores.npz', 'F1': 'arms/F1_scores.npz',
        'F1_sw': 'arms/F1_sw_scores.npz', 'NCM': 'host/host_aug_ncm_scores.npz'}


def key(arm, r):
    return f'ncm__r{r}_K5_acq' if arm == 'NCM' else f'r{r}_K5_acq'


def per_rep(S, y):
    cr = ag.tie_credit(S, y); isn = y >= NB
    b, n = cr[~isn].mean(), cr[isn].mean()
    w = ag.tie_credit(S[isn][:, NB:], y[isn] - NB).mean()
    return 100 * b, 100 * n, (200 * b * n / (b + n) if b + n > 0 else 0.0), 100 * w


def main():
    folds = [f for f in range(C['N_FOLDS']) if os.path.exists(f'{R0}/EOC_f{f}/host/host_aug_ncm.json')]
    per = {a: dict(base=[], new=[], HA=[], within_new=[], R=[]) for a in ARMS}
    hwsw = {p: dict(d_new=[], identical_rows=[], first_index=[]) for p in (('F', 'F_sw'), ('F1', 'F1_sw'))}
    mb, mb_h, mb_cl, nan_reps = [], [], [], []
    grid_n = 81
    for f in folds:
        y = np.load(f'{R0}/EOC_f{f}/feat/f_clite.npz')['yte']
        Z = {a: np.load(f'{R0}/EOC_f{f}/{p}') for a, p in ARMS.items()}
        reps = {a: sorted(int(k.split('__')[-1].split('_')[0][1:]) for k in Z[a].files) for a in ARMS}
        for a in ARMS:
            v = np.array([per_rep(Z[a][key(a, r)].astype(np.float32), y) for r in reps[a]])
            for i, q in enumerate(('base', 'new', 'HA', 'within_new')):
                per[a][q].append(float(v[:, i].mean()))
            per[a]['R'].append(len(reps[a]))
        for hw, sw in hwsw:
            common = sorted(set(reps[hw]) & set(reps[sw])); d, idr, fia = [], [], []
            for r in common:
                Sh, Ss = Z[hw][key(hw, r)], Z[sw][key(sw, r)]
                d.append(per_rep(Sh.astype(np.float32), y)[1] - per_rep(Ss.astype(np.float32), y)[1])
                idr.append(float(np.mean(np.all((Sh == Sh.max(1, keepdims=True)) == (Ss == Ss.max(1, keepdims=True)), 1))))
                fia.append(float(np.mean(Sh.argmax(1) == Ss.argmax(1))))
            hwsw[(hw, sw)]['d_new'].append(float(np.mean(d))); hwsw[(hw, sw)]['identical_rows'].append(float(np.mean(idr)))
            hwsw[(hw, sw)]['first_index'].append(float(np.mean(fia)))
        # quantity 4: chip F new-class accuracy at NCM's base accuracy (and NCM new at F's base), paired repeats
        m1, m2, mcl = [], [], []
        for r in sorted(set(reps['F']) & set(reps['NCM'])):
            curves = {}
            for nm, S in (('c', Z['F'][key('F', r)]), ('h', Z['NCM'][key('NCM', r)])):
                S = S.astype(np.float32); fin = S[np.isfinite(S)]; span = float(fin.max() - fin.min()) if fin.size else 1.0
                curves[nm] = ag.bias_curve(S, y, NB, np.linspace(-span, span, grid_n))
            i0 = grid_n // 2
            bh0, nh0 = curves['h'][0][i0], curves['h'][1][i0]; bc0, nc0 = curves['c'][0][i0], curves['c'][1][i0]
            v1 = ag.new_at_base(*curves['c'], bh0); m1.append(v1 - nh0); m2.append(nc0 - ag.new_at_base(*curves['h'], bc0))
            if not np.isfinite(v1):
                nan_reps.append(dict(fold=f, rep=r))
            o = np.argsort(curves['c'][0], kind='stable')   # sensitivity: clamp at the curve end instead of NaN
            mcl.append(float(np.interp(bh0, curves['c'][0][o], curves['c'][1][o])) - nh0)
        mb.append(100 * float(np.nanmean(m1)) if np.any(np.isfinite(m1)) else math.nan)
        mb_cl.append(100 * float(np.mean(mcl)))
        mb_h.append(100 * float(np.nanmean(m2)) if np.any(np.isfinite(m2)) else math.nan)

    ci = lambda v: ag.corrected_ci(np.asarray(v, float)[np.isfinite(v)])
    res = dict(label='oracle features, not FSCIL, exploratory', addendum='ADDENDUM_V7_joint.md', folds=folds,
               chance=CH, rho0=C['RHO0'], level=C['LEVEL'],
               q1_levels={a: {**{q: per[a][q] for q in ('base', 'new', 'HA', 'within_new', 'R')},
                              'mean': {q: float(np.mean(per[a][q])) for q in ('base', 'new', 'HA', 'within_new')}} for a in ARMS},
               q2_hw_minus_sw={f'{hw}-{sw}': dict(per_fold=v['d_new'], ci=ci(v['d_new']),
                                                   identical_maxset_rows_per_fold=v['identical_rows'],
                                                   identical_maxset_rows_mean=float(np.mean(v['identical_rows'])),
                                                   identical_maxset_definition='fraction of test rows whose full set of tied maximum classes is identical',
                                                   first_index_argmax_agreement_mean=float(np.mean(v['first_index'])))
                               for (hw, sw), v in hwsw.items()},
               q3_ratio_F_vs_NCM=ag.fset(per['F']['new'], per['NCM']['new'], CH),
               q4=dict(F_new_at_NCM_base_minus_NCM_new=dict(per_fold=mb, ci=ci(mb), n_paired_reps=int(sum(per['F']['R'])),
                                                            reps_outside_curve_range_dropped=nan_reps,
                                                            sensitivity_clamped=dict(per_fold=mb_cl, ci=ci(mb_cl),
                                                                note='curve end clamped instead of NaN (post-run, after independent verification)')),
                       F_new_minus_NCM_new_at_F_base=dict(per_fold=mb_h, ci=ci(mb_h)),
                       within_new_F_minus_NCM=dict(per_fold=list(np.subtract(per['F']['within_new'], per['NCM']['within_new'])),
                                                   ci=ci(np.subtract(per['F']['within_new'], per['NCM']['within_new'])))),
               note='F/F1 R = 10, F_sw/F1_sw/NCM R = 30 (level means over each arm\'s repeats); HW-SW and matched-base on paired repeats.')
    ag.write_strict(OUT, ag.strict_json(res))
    print(OUT)


if __name__ == '__main__':
    main()
