"""Item 3: independence-assuming fold-level diagnostics (protocol §11.1: two-stage bootstrap over folds then the 5 new
types within fold, B = 20,000, seed [2027, 4242]; exact sign-flip over 2^8; sign test; Wilcoxon; leave-one-fold-out
jackknife). They assume folds are exchangeable/independent, which they are not (folds share 30 of 35 base types,
the test images of base classes and much of the backbone training data); the protocol says they never change a region.
(a) Primary theta_new: registered and ALREADY COMPUTED by exp/v7_aggregate.py -> summary_EOC.json 'diagnostics'; copied
    here verbatim. Additions for d_1 = F - NCM (sign test, Wilcoxon) not in the aggregate are recomputed (post hoc).
(b) Matched-base comparison (chip new - NCM new at the chip's own base accuracy; registered bias sweep §11.5, K5):
    the §11.1 diagnostics were not computed for it in the registered run; they are computed here (post hoc application
    of registered definitions). The per-type values for the bootstrap's second stage use the same bias sweep
    (v7_aggregate.bias_curve with 81 offsets, linear interpolation new_at_base), read per new type."""
import itertools, math
import numpy as np
from _common import *
import v7_aggregate as va

B = 20000


def signflip(d):
    d = np.asarray(d, float); n = len(d)
    s = np.array(list(itertools.product([1, -1], repeat=n))); m = (s * d).mean(1); o = d.mean()
    return dict(p_greater=float(np.mean(m >= o - 1e-12)), p_less=float(np.mean(m <= o + 1e-12)),
                p_two_sided=float(np.mean(np.abs(m) >= abs(o) - 1e-12)), n_perm=len(m))


def simple_tests(d):
    d = np.asarray(d, float); npos = int((d > 0).sum()); nz = int((d != 0).sum())
    return dict(signflip=signflip(d),
                sign_test=dict(n_pos=npos, n_nonzero=nz, p_greater=float(stats.binomtest(npos, nz, 0.5, alternative='greater').pvalue),
                               p_less=float(stats.binomtest(npos, nz, 0.5, alternative='less').pvalue),
                               p_two_sided=float(stats.binomtest(npos, nz, 0.5).pvalue)),
                wilcoxon=dict(p_greater=float(stats.wilcoxon(d, alternative='greater').pvalue),
                              p_less=float(stats.wilcoxon(d, alternative='less').pvalue),
                              p_two_sided=float(stats.wilcoxon(d).pvalue), method='exact (n = 8, no ties/zeros)'))


def jack_mean(d):
    d = np.asarray(d, float); n = len(d); rows = []
    for i in range(n):
        k = np.delete(d, i); c = ci(k); rows.append(dict(left_out=i, mean=c['mean'], lo=c['lo'], hi=c['hi']))
    th = np.array([r['mean'] for r in rows])
    return dict(rows=rows, se_jackknife=float(math.sqrt((n - 1) / n * ((th - th.mean()) ** 2).sum())),
                range_of_means=[float(th.min()), float(th.max())], all_intervals_exclude_0=bool(all(r['hi'] < 0 or r['lo'] > 0 for r in rows)))


def boot2(M):
    """M: (n_folds, n_types) per-type differences. Same scheme and stream as v7_aggregate.diagnostics."""
    g = np.random.default_rng(vc.BOOT_SEED); n, k = M.shape
    fi = g.integers(0, n, (B, n)); ti = g.integers(0, k, (B, n, k))
    bs = M[fi[..., None], ti].mean(2).mean(1)
    return dict(B=B, seed=vc.BOOT_SEED, mean=float(M.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                P_boot_gt0=float((bs > 0).mean()), P_boot_lt0=float((bs < 0).mean()))


def matched_base_per_type(n_beta=81):
    fold_vals, M = [], []
    for f in FOLDS:
        y = np.load(f'{RUNS}/EOC_f{f}/feat/f_clite.npz')['yte']; isn = y >= NB
        zc = np.load(f'{RUNS}/EOC_f{f}/arms/F_scores.npz'); zh = np.load(f'{RUNS}/EOC_f{f}/host/host_aug_scores.npz')
        per_rep, per_rep_type = [], []
        for r in range(30):
            Sc = zc[f'r{r}_K5_acq'].astype(np.float32); Sh = zh[f'ncm__r{r}_K5_acq'].astype(np.float32)
            curves, ptype = {}, {}
            for nm, S in (('c', Sc), ('h', Sh)):
                fin = S[np.isfinite(S)]; span = float(fin.max() - fin.min()) if fin.size else 1.0
                betas = np.linspace(-span, span, n_beta); bcur, ncur, tcur = [], [], []
                for be in betas:
                    S2 = S.copy(); S2[:, NB:] += np.float32(be); cr = va.tie_credit(S2, y)
                    bcur.append(cr[~isn].mean()); ncur.append(cr[isn].mean())
                    tcur.append([cr[y == NB + j].mean() for j in range(NN)])
                curves[nm] = (np.array(bcur), np.array(ncur), np.array(tcur))
            i0 = n_beta // 2
            bc0, nc0, tc0 = curves['c'][0][i0], curves['c'][1][i0], curves['c'][2][i0]
            hb, hn, ht = curves['h']
            d_all = nc0 - va.new_at_base(hb, hn, bc0)                        # identical to v7_aggregate (m2)
            d_type = np.array([tc0[j] - va.new_at_base(hb, ht[:, j], bc0) for j in range(NN)])
            per_rep.append(d_all); per_rep_type.append(d_type)
        fold_vals.append(100 * np.nanmean(per_rep)); M.append(100 * np.nanmean(np.array(per_rep_type), 0))
        assert np.all(np.isfinite(per_rep))
    return np.array(fold_vals), np.array(M)


def main():
    S = load_json(SUMMARY)
    reg = S['diagnostics']
    pt = S['per_type']['rows']
    ch = np.array([[r['chip_F'] for r in pt if r['fold'] == f] for f in FOLDS]); ho = np.array([[r['host_ncm_aug'] for r in pt if r['fold'] == f] for f in FOLDS])
    d1 = ch.mean(1) - ho.mean(1); dr0 = (ch.mean(1) - 2.5) - 0.8 * (ho.mean(1) - 2.5)
    rb = boot2(ch - ho)   # reproduce the registered bootstrap of d_1 from the registered per-type rows
    primary = dict(status='REGISTERED (§11.1) and computed in the registered run (exp/v7_aggregate.py -> docs/paper/evidence/v7/summary_EOC.json '
                          '"diagnostics"); not reported in the paper (S4 lists them as released)',
                   registered_output=reg,
                   fold_values=dict(d_r0=dr0.tolist(), d_1=d1.tolist(), definitions='d_r0 = (F - c) - 0.8 (NCM - c), d_1 = F - NCM, '
                                    'new-class points, c = 2.5; fold mean over 30 repeats'),
                   reproduction=dict(two_stage_bootstrap_d_1=rb,
                                     matches_registered=bool(abs(rb['ci95'][0] - reg['two_stage_bootstrap']['d_1']['ci95'][0]) < 1e-9 and
                                                             abs(rb['ci95'][1] - reg['two_stage_bootstrap']['d_1']['ci95'][1]) < 1e-9)),
                   post_hoc_additions_for_d_1=simple_tests(d1), jackknife_of_d_1=jack_mean(d1))
    mb, Mt = matched_base_per_type()
    reg_mb = np.array(S['scores']['by_K']['K5']['bias_sweep']['chip_new_minus_host_new_at_chip_base']['per_fold'])
    matched = dict(status='POST HOC application of the §11.1 diagnostic definitions to the registered matched-base comparison '
                          '(bias sweep §11.5); not computed in the registered run',
                   fold_values=mb.tolist(), max_abs_dev_vs_registered_fold_values=float(np.abs(mb - reg_mb).max()),
                   per_type_matrix=Mt.tolist(), per_type_mean_equals_fold_value=float(np.abs(Mt.mean(1) - mb).max()),
                   corrected_ci=ci(mb), tests=simple_tests(mb), jackknife=jack_mean(mb), two_stage_bootstrap=boot2(Mt),
                   per_type_counts=dict(n_types=int(Mt.size), n_negative=int((Mt < 0).sum())))
    out = dict(label='Independence-assuming diagnostics; they treat the 8 folds (and, in the bootstrap, the 5 new types within a '
                     'fold) as exchangeable/independent units. Folds share base types, base-class test images and backbone '
                     'training data, so these p values and intervals are anti-conservative and never change a region.',
               primary_theta_new=primary, matched_base=matched, inputs={'summary_EOC.json_sha256': sha(SUMMARY)})
    print(write('a3_fold_diagnostics.json', out))
    print(json.dumps(clean(dict(prim=primary['post_hoc_additions_for_d_1'], jk1=primary['jackknife_of_d_1']['range_of_means'], rb=primary['reproduction']['matches_registered'],
                                mb_dev=matched['max_abs_dev_vs_registered_fold_values'], mbci=matched['corrected_ci'], tests=matched['tests'],
                                jk=matched['jackknife']['range_of_means'], jkx=matched['jackknife']['all_intervals_exclude_0'], boot=matched['two_stage_bootstrap'],
                                cnt=matched['per_type_counts'], eq=matched['per_type_mean_equals_fold_value'])), indent=0))


if __name__ == '__main__':
    main()
