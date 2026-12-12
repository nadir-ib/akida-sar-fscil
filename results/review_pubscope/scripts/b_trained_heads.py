"""Review (pubscope) Task A: gradient-trained linear head (logistic regression) and Hamming 1-NN on the frozen binary
features, compared with chip arm F and with binary NCM(aug), using the exact-sweep helpers of exp/v7_posthoc.py.

POST HOC, host-only, descriptive. Reads runs_v7/EOC_f*/{host/host_aug_scores.npz, arms/F_scores.npz, feat/f_clite.npz,
host/host_aug.json}; imports exp/v7_posthoc.py, exp/v7_aggregate.py, exp/v7_validate_fold.py unchanged; writes only
docs/paper/evidence/review_pubscope/B_trained_heads.json.

Settings as v7_posthoc: K = 5, step case, final session, test_30, acquisition shots, aug, seen readout with exact tie
credit; unit = fold (mean over 30 repeats), n = 8, corrected 95% CI rho0 = 0.125 (va.corrected_ci).
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python <this file>
"""
import os, sys, json, warnings
from multiprocessing import Pool
import numpy as np
REPO = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{REPO}/exp')
import v7_posthoc as ph          # noqa: E402  (helpers only; main() is not called)
import v7_aggregate as va        # noqa: E402
import v7_validate_fold as vf    # noqa: E402

ROOT = f'{REPO}/runs_v7'
OUT = f'{REPO}/docs/paper/evidence/review_pubscope/B_trained_heads.json'
FOLDS, R, K = list(range(8)), 30, 5
HEADS = ['ncm', 'logreg', 'logreg_default', 'nn1']
MEMBERS = ['chip'] + HEADS


def fold_worker(f):
    warnings.filterwarnings('ignore', 'Mean of empty slice')
    y = np.load(f'{ROOT}/EOC_f{f}/feat/f_clite.npz')['yte']
    zc = np.load(f'{ROOT}/EOC_f{f}/arms/F_scores.npz'); zh = np.load(f'{ROOT}/EOC_f{f}/host/host_aug_scores.npz')
    per = {m: dict(base0=[], new0=[], ha0=[], wn=[], ausuc=[], maxbase=[]) for m in MEMBERS}
    pair = {}                       # (A, B) -> list over reps: A new0 - B new at A base0 (exact sweep)
    for rep in range(R):
        lev, d0 = {}, {}
        for m in MEMBERS:
            S = zc[vf.score_key(rep, K, 'acq')] if m == 'chip' else zh[vf.score_key(rep, K, 'acq', m)]
            S = np.asarray(S, np.float64)
            assert np.all(np.isfinite(S))
            beta, Bc, Nc, _ = ph.exact_frontier(S, y)
            b0, n0 = ph.default_point(S, y); lv = ph.levels(Bc, Nc)
            lev[m] = lv; d0[m] = (b0, n0)
            per[m]['base0'].append(b0); per[m]['new0'].append(n0); per[m]['ha0'].append(float(ph.ha(b0, n0)))
            per[m]['wn'].append(ph.within_new(S, y)); per[m]['ausuc'].append(ph.ausuc(Bc, Nc)); per[m]['maxbase'].append(float(lv[0][-1]))
        for a in MEMBERS:
            for b in MEMBERS:
                if a != b:
                    pair.setdefault(f'{a}|{b}', []).append(float(d0[a][1] - ph.new_at_exact(lev[b], d0[a][0])[0]))
    return f, per, pair


def load_fit_info():
    """logreg / logreg_default iterations and convergence warnings, K5 step acq aug, all sessions (from host_aug.json)."""
    out = {h: dict(n_fits=0, n_conv_warning=0, max_n_iter=0) for h in ('logreg', 'logreg_default')}
    for f in FOLDS:
        d = json.load(open(f'{ROOT}/EOC_f{f}/host/host_aug.json'))
        for r in d['runs']:
            if r['K'] == K and r['mode'] == 'step' and r['shot_mode'] == 'acq':
                for s in r['logreg_fit']:
                    for h, v in s.items():
                        out[h]['n_fits'] += 1; out[h]['n_conv_warning'] += int(v['conv_warning'])
                        out[h]['max_n_iter'] = max(out[h]['max_n_iter'], v['n_iter'])
    return out


def main():
    with Pool(8) as p:
        got = {f: (per, pair) for f, per, pair in p.map(fold_worker, FOLDS)}
    lvl = {m: {k: np.array([np.mean(got[f][0][m][k]) for f in FOLDS]) for k in got[0][0][m]} for m in MEMBERS}
    # AUSUC in points (x100) to match the manuscript's reporting of -1.83
    for m in MEMBERS:
        lvl[m]['ausuc_pts'] = 100 * lvl[m]['ausuc']

    def matched(a, b):
        fm = [ph.fold_mean(got[f][1][f'{a}|{b}']) for f in FOLDS]
        return ph.summarize([x for x, _ in fm], [n for _, n in fm])

    def neg(d):
        """b|a (B new0 - A new at B base) turned into A - B at B's base: A new at B base - B new0."""
        g = lambda v: None if v is None else -v
        out = dict(d); out['per_fold'] = [g(x) if x == x else x for x in d['per_fold']]
        out['mean'] = g(d['mean']); out['ci95'] = None if d['ci95'] is None else [-d['ci95'][1], -d['ci95'][0]]
        out['n_neg'], out['n_pos'] = d['n_pos'], d['n_neg']
        return out

    def diffs(a, b):
        """a - b on every level statistic, plus matched (a new at own base minus b new at a's base)."""
        return dict(default_new=ph.summarize(lvl[a]['new0'] - lvl[b]['new0']),
                    default_base=ph.summarize(lvl[a]['base0'] - lvl[b]['base0']),
                    default_HA=ph.summarize(lvl[a]['ha0'] - lvl[b]['ha0']),
                    within_new=ph.summarize(lvl[a]['wn'] - lvl[b]['wn']),
                    AUSUC_points=ph.summarize(lvl[a]['ausuc_pts'] - lvl[b]['ausuc_pts']),
                    exact_matched_new_at_A_base=matched(a, b),
                    exact_matched_new_at_B_base=neg(matched(b, a)))

    levels = {m: {k: dict(mean=float(v.mean()), per_fold=v.tolist()) for k, v in lvl[m].items()} for m in MEMBERS}
    comps = {}
    for h in ('ncm', 'logreg', 'logreg_default', 'nn1'):
        comps[f'chip - {h}'] = diffs('chip', h)
    for h in ('logreg', 'logreg_default', 'nn1'):
        comps[f'{h} - ncm'] = diffs(h, 'ncm')
    # reproduction checks against docs/paper/evidence/v7_posthoc/posthoc.json
    P = json.load(open(f'{REPO}/docs/paper/evidence/v7_posthoc/posthoc.json'))
    au = next(c for c in P['AUSUC']['comparisons'] if c['earlier'] == 'binary NCM(aug)' and c['later'] == 'F chip')['diff']
    ex = P['S11_exact_vs_grid81']['by_K']['K5']['chip_new_minus_host_new_at_chip_base']['exact']
    cn = comps['chip - ncm']
    checks = [ph.check('chip - NCM AUSUC (points) mean vs posthoc.json x100', cn['AUSUC_points']['mean'], 100 * au['mean'], 1e-9),
              ph.check('chip - NCM AUSUC CI lo', cn['AUSUC_points']['ci95'][0], 100 * au['ci95'][0], 1e-9),
              ph.check('chip - NCM AUSUC CI hi', cn['AUSUC_points']['ci95'][1], 100 * au['ci95'][1], 1e-9),
              ph.check('chip - NCM exact matched at chip base (7.96) mean', cn['exact_matched_new_at_A_base']['mean'], ex['mean'], 1e-9),
              ph.check('chip - NCM exact matched CI lo', cn['exact_matched_new_at_A_base']['ci95'][0], ex['ci95'][0], 1e-9),
              ph.check('chip - NCM exact matched CI hi', cn['exact_matched_new_at_A_base']['ci95'][1], ex['ci95'][1], 1e-9)]
    out = dict(label='POST HOC (review pubscope, Task A); descriptive; oracle operating point for the matched (exact-sweep) statistic',
               settings=dict(K=K, case='step, final session', test='test_30', shots='acquisition-distinct, aug', readout='seen, exact tie credit',
                             unit='fold (mean over 30 repeats)', n_folds=8, ci='95% corrected t, rho0 = 0.125, df = 7',
                             units='points; AUSUC x100 (fraction in posthoc.json)'),
               members=dict(chip='runs_v7/EOC_f*/arms/F_scores.npz', ncm='host_aug_scores ncm (binary NCM aug)',
                            logreg='host_aug_scores logreg (tuned C, D-TUNE)', logreg_default='host_aug_scores logreg_default (protocol-draft C rule)',
                            nn1='host_aug_scores nn1 (Hamming 1-NN)'),
               definitions=dict(exact_matched_new_at_A_base="per repeat: A's default new accuracy minus B's new accuracy on B's exact offset "
                                "frontier at A's default base accuracy (v7_posthoc.new_at_exact); NaN when A's base is outside B's frontier "
                                "(counted; fold value = nanmean). For A = chip, B = ncm this is the manuscript's 7.96 figure.",
                                exact_matched_new_at_B_base="per repeat: A's new accuracy on A's exact frontier at B's default base accuracy "
                                "minus B's default new accuracy; NaN when B's base is outside A's frontier (counted)",
                                maxbase='per repeat, the largest base accuracy on the member frontier (offset -> -inf)'),
               logreg_fit=load_fit_info(), levels=levels, comparisons=comps, checks=checks,
               n_mismatch=sum(c['result'] != 'MATCH' for c in checks))
    va.write_strict(OUT, out) if hasattr(va, 'write_strict') else json.dump(out, open(OUT, 'w'), indent=1)
    for c in checks:
        print(c['result'], c['check'], c['recomputed'], c['reference'])
    for m in MEMBERS:
        print(m, {k: round(float(v.mean()), 3) for k, v in lvl[m].items()})
    for k, v in comps.items():
        print(k, {s: (round(x['mean'], 2) if x['mean'] is not None else None, [round(c, 2) for c in x['ci95']] if x['ci95'] else None,
                      f"{x['n_neg']}-/{x['n_pos']}+", x.get('nan_repeats_total')) for s, x in v.items()})


if __name__ == '__main__':
    main()
