"""Item 2: per-type new-class accuracy and error structure, K = 5 single incremental session (step), test_30,
acquisition-distinct augmented shots, R = 30; chip arm F (seen readout = all 40 classes at the final step session)
vs binary NCM(aug). Source: saved final-session score matrices (arms/F_scores.npz 'r{rep}_K5_acq', float16 exact
integers; host/host_aug_scores.npz 'ncm__r{rep}_K5_acq') and feat/f_clite.npz yte; type names from manifests.
Exact tie credit: each test image distributes unit mass equally over the columns holding the row maximum.
Registered (protocol §11.5, descriptive): per-type differences for all 40 types, new->base confusion mass (chip vs
host), confusion among new classes, subclass covariate. Post hoc: per-base-class absorber breakdown, chip-NCM
agreement on the absorbing base class, the F_sw reference agreement, and the figure."""
import numpy as np
from _common import *

R = 30


def dist(S):
    S = S.astype(np.float32); m = S == S.max(1, keepdims=True)
    return m / m.sum(1, keepdims=True)


def main():
    rows, fold_stats, absorb_all = [], [], {}
    for f in FOLDS:
        man = manifest(f); base_t, new_t = man['base_types'], man['new_types']
        sub = {t: c.get('subclass') for t, c in man['classes'].items()}
        y = np.load(f'{RUNS}/EOC_f{f}/feat/f_clite.npz')['yte']; isn = y >= NB; yn = y[isn]
        zc = np.load(f'{RUNS}/EOC_f{f}/arms/F_scores.npz'); zh = np.load(f'{RUNS}/EOC_f{f}/host/host_aug_scores.npz')
        zs = np.load(f'{RUNS}/EOC_f{f}/arms/F_sw_scores.npz')
        Pc = np.zeros((isn.sum(), 40)); Ph = np.zeros_like(Pc); Ps = np.zeros_like(Pc)
        agree_ch, agree_cs, base_both, top1_same = [], [], [], []
        for r in range(R):
            dc = dist(zc[f'r{r}_K5_acq'][isn]); dh = dist(zh[f'ncm__r{r}_K5_acq'][isn]); ds = dist(zs[f'r{r}_K5_acq'][isn])
            Pc += dc / R; Ph += dh / R; Ps += ds / R
            # expected probability that chip and NCM send the same image to the same BASE class (independent tie draws)
            agree_ch.append((dc[:, :NB] * dh[:, :NB]).sum(1)); agree_cs.append((dc[:, :NB] * ds[:, :NB]).sum(1))
            base_both.append(dc[:, :NB].sum(1) * dh[:, :NB].sum(1))
        agree_ch = np.mean(agree_ch, 0); agree_cs = np.mean(agree_cs, 0); base_both = np.mean(base_both, 0)
        for j, t in enumerate(new_t):
            cls = NB + j; m = yn == cls
            mc, mh, ms = Pc[m].mean(0), Ph[m].mean(0), Ps[m].mean(0)       # per-type mean confusion distribution
            # type-level baseline: agreement expected if chip and NCM errors were independent given the type
            base_ind = float((mc[:NB] * mh[:NB]).sum())
            ordc = np.argsort(-mc[:NB]); ordh = np.argsort(-mh[:NB])
            top = lambda mm, o: [dict(base_type=base_t[i], subclass=sub.get(base_t[i]), mass=100 * float(mm[i])) for i in o[:3]]
            rows.append(dict(fold=f, type=t, subclass=sub.get(t),
                             shares_subclass_with_base=sub.get(t) in {sub.get(b) for b in base_t},
                             chip_F_new=100 * float(mc[cls]), ncm_new=100 * float(mh[cls]), F_sw_new=100 * float(ms[cls]),
                             diff_chip_minus_ncm=100 * float(mc[cls] - mh[cls]),
                             chip_to_base=100 * float(mc[:NB].sum()), ncm_to_base=100 * float(mh[:NB].sum()),
                             chip_to_other_new=100 * float(mc[NB:].sum() - mc[cls]), ncm_to_other_new=100 * float(mh[NB:].sum() - mh[cls]),
                             chip_top3_absorbers=top(mc, ordc), ncm_top3_absorbers=top(mh, ordh),
                             top1_absorber_same=bool(ordc[0] == ordh[0]),
                             absorber_profile_cosine=float(mc[:NB] @ mh[:NB] / np.linalg.norm(mc[:NB]) / np.linalg.norm(mh[:NB])),
                             image_level_same_base_class=100 * float(agree_ch[m].mean()),
                             image_level_same_base_class_if_independent_given_type=100 * base_ind,
                             both_to_base=100 * float(base_both[m].mean()),
                             chip_vs_F_sw_same_base_class=100 * float(agree_cs[m].mean())))
            for i, b in enumerate(base_t):
                a = absorb_all.setdefault(b, dict(chip=0.0, ncm=0.0, n_new_types=0, subclass=sub.get(b)))
                a['chip'] += float(mc[i]); a['ncm'] += float(mh[i])
        for b in base_t:
            absorb_all[b]['n_new_types'] += 5
    # fold-level summaries (unit = fold)
    def fold_vec(k):
        return np.array([np.mean([r[k] for r in rows if r['fold'] == f]) for f in FOLDS])
    summ = {k: dict(chip=ci(fold_vec(a)), ncm=ci(fold_vec(b)), diff=ci(fold_vec(a) - fold_vec(b)))
            for k, (a, b) in dict(new=('chip_F_new', 'ncm_new'), to_base=('chip_to_base', 'ncm_to_base'),
                                  to_other_new=('chip_to_other_new', 'ncm_to_other_new')).items()}
    summ['image_level_same_base_class'] = dict(chip_ncm=ci(fold_vec('image_level_same_base_class')),
                                              independent_given_type_baseline=ci(fold_vec('image_level_same_base_class_if_independent_given_type')),
                                              excess=ci(fold_vec('image_level_same_base_class') - fold_vec('image_level_same_base_class_if_independent_given_type')),
                                              both_to_base=ci(fold_vec('both_to_base')),
                                              chip_F_sw_reference=ci(fold_vec('chip_vs_F_sw_same_base_class')))
    summ['conditional_same_base_given_both_to_base'] = float(np.mean([r['image_level_same_base_class'] for r in rows]) /
                                                             np.mean([r['both_to_base'] for r in rows]) * 100)
    summ['top1_absorber_same_types'] = int(sum(r['top1_absorber_same'] for r in rows))
    summ['absorber_profile_cosine_median'] = float(np.median([r['absorber_profile_cosine'] for r in rows]))
    d = np.array([r['diff_chip_minus_ncm'] for r in rows])
    summ['per_type_diff'] = dict(n_types=len(d), n_chip_higher=int((d > 0).sum()), n_chip_lower=int((d < 0).sum()),
                                 median=float(np.median(d)), min=float(d.min()), max=float(d.max()),
                                 note='types share folds (5 per fold), so types are not independent units; no test')
    fl = [r['diff_chip_minus_ncm'] for r in rows if r['shares_subclass_with_base']]; nf = [r['diff_chip_minus_ncm'] for r in rows if not r['shares_subclass_with_base']]
    summ['subclass_covariate'] = dict(n_flagged=len(fl), n_unflagged=len(nf), mean_flagged=float(np.mean(fl)), mean_unflagged=float(np.mean(nf)))
    # absorbers: total mass received over the 8 folds, normalised per new-type exposure (each base type is base in 7 folds)
    ab = [dict(base_type=b, subclass=v['subclass'], chip_mass_per_new_type=100 * v['chip'] / v['n_new_types'],
               ncm_mass_per_new_type=100 * v['ncm'] / v['n_new_types'], n_new_types_exposed=v['n_new_types']) for b, v in absorb_all.items()]
    ab.sort(key=lambda a: -a['chip_mass_per_new_type'])
    xc = np.array([a['chip_mass_per_new_type'] for a in ab]); xh = np.array([a['ncm_mass_per_new_type'] for a in ab])
    absorbers = dict(rows=ab, spearman_chip_vs_ncm=float(stats.spearmanr(xc, xh)[0]),
                     share_top5_chip=float(np.sort(xc)[::-1][:5].sum() / xc.sum() * 100),
                     share_top5_ncm=float(np.sort(xh)[::-1][:5].sum() / xh.sum() * 100),
                     note='mass = average fraction of a new type\'s test images (tie credit) assigned to this base type, '
                          'over the 35 new types it faced as a base type (7 folds x 5)')
    # cross-check with registered per_type in summary_EOC.json
    reg = {(r['fold'], r['type']): r for r in load_json(SUMMARY)['per_type']['rows']}
    dev = max(max(abs(r['chip_F_new'] - reg[(r['fold'], r['type'])]['chip_F']), abs(r['ncm_new'] - reg[(r['fold'], r['type'])]['host_ncm_aug'])) for r in rows)
    out = dict(label='Per-type differences and new->base mass are registered descriptive analyses (§11.5) not reported in the paper; '
                     'absorber breakdown, chip-NCM agreement and the F_sw reference are post hoc',
               settings='K5 step, final session, test_30, acq shots, R = 30, exact tie credit over all 40 classes; '
                        'fold CI = corrected t, rho0 = 0.125, n = 8',
               per_type=rows, summary=summ, absorbers=absorbers,
               checks=dict(max_abs_dev_vs_registered_per_type=dev,
                           chip_new_mean=float(np.mean([r['chip_F_new'] for r in rows])),
                           ncm_new_mean=float(np.mean([r['ncm_new'] for r in rows]))),
               agreement_definition='image_level_same_base_class = mean over images and repeats of sum_b p_chip(b) p_ncm(b) over '
                                    'base classes b (p = tie-credit distribution); baseline = sum_b m_chip(b|type) m_ncm(b|type) with '
                                    'm the per-type mean distribution, i.e. agreement expected if the two learners erred independently '
                                    'given the type')
    print(write('a2_per_type_errors.json', out))
    figure(rows)
    print(json.dumps(clean(summ), indent=0)[:2500]); print('dev', dev)
    for a in ab[:8]:
        print(a)
    print('spearman', absorbers['spearman_chip_vs_ncm'], absorbers['share_top5_chip'], absorbers['share_top5_ncm'])


def figure(rows):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    COL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']  # dataviz categorical, fixed order
    rs = sorted(rows, key=lambda r: r['diff_chip_minus_ncm'])
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
    fig.patch.set_facecolor('#fcfcfb'); ax.set_facecolor('#fcfcfb')
    x = np.arange(len(rs))
    for i, r in enumerate(rs):
        ax.bar(i, r['diff_chip_minus_ncm'], width=0.72, color=COL[r['fold']], edgecolor='#fcfcfb', linewidth=1)
        v = r['diff_chip_minus_ncm']
        ax.text(i, v + (0.25 if v >= 0 else -0.25), str(r['fold']), ha='center', va='bottom' if v >= 0 else 'top', fontsize=6, color='#52514e')
    ax.axhline(0, color='#52514e', lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([r['type'].replace('_', ' ') for r in rs], rotation=90, fontsize=6, color='#0b0b0b')
    ax.set_ylabel('Chip F − binary NCM, new-class accuracy (points)', fontsize=8, color='#0b0b0b')
    ax.tick_params(axis='y', labelsize=7, colors='#52514e')
    ax.grid(axis='y', color='#e6e5e0', lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#b5b4ad')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL[f], label=f'Fold {f}') for f in FOLDS], ncol=8, fontsize=7, frameon=False,
              loc='upper left', bbox_to_anchor=(0, 1.12))
    ax.set_title('Per-type difference, K = 5, 30 repeats per fold (draft; number above each bar = fold)', fontsize=8, loc='left', pad=22, color='#0b0b0b')
    fig.tight_layout()
    p = f'{OUT}/a2_per_type_diff.png'; fig.savefig(p, facecolor=fig.get_facecolor()); print(p)


if __name__ == '__main__':
    main()
