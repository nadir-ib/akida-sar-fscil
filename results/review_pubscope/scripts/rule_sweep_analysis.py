"""POST HOC (review_pubscope): F_sw_tuned vs binary NCM(aug) and vs F_sw (registered), K5 step, test_30, acq aug,
seen readout, exact tie credit. Unit = fold (mean over 30 repeats), n = 8, Nadeau-Bengio corrected 95% CI (rho0 0.125,
df 7). Imports the helpers of exp/v7_posthoc.py (exact_frontier, default_point, levels, new_at_exact, ha, within_new,
new_to_base_mass, ausuc, fold_mean, summarize, CHAIN) unchanged. Reference pairs (NCM -> F_sw) are recomputed and
checked against docs/paper/evidence/v7_posthoc/posthoc.json.
Output: docs/paper/evidence/review_pubscope/RULE_SWEEP.json (analysis section merged with the grid summary)."""
import os, sys, json, time, warnings
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/exp')
import numpy as np
import v7_posthoc as vp
import v7_validate_fold as vf

D = '/home/umut/DEV/Radar-Classification/docs/paper/evidence/review_pubscope'
ROOT = vp.ROOT; R = vp.R; FOLDS = vp.FOLDS
MEM = ['binary NCM(aug)', 'F_sw', 'F_sw_tuned']
PAIRS = [('binary NCM(aug)', 'F_sw_tuned'), ('F_sw', 'F_sw_tuned'), ('binary NCM(aug)', 'F_sw')]
FIXED = [30.0, 36.0]
TAG = sys.argv[1] if len(sys.argv) > 1 else 'F_sw_tuned'   # score file tag; member is always called F_sw_tuned


def scores(f, rep, files, tuned):
    out = {nm: files[fp][vf.score_key(rep, 5, 'acq', head)] for nm, fp, head in vp.CHAIN}
    out['F_sw_tuned'] = tuned[f'r{rep}_K5_acq']
    return out


def worker(f):
    warnings.filterwarnings('ignore', 'Mean of empty slice')
    y = np.load(f'{ROOT}/EOC_f{f}/feat/f_clite.npz')['yte']
    files = {p: np.load(f'{ROOT}/EOC_f{f}/{p}') for p in {m[1] for m in vp.CHAIN}}
    tuned = np.load(f'{D}/scores/{TAG}_f{f}.npz')
    per = {nm: {k: [] for k in ('base0', 'new0', 'ha0', 'maxHA', 'wn', 'n2b', 'ausuc', 'common_chain', 'common_all')
                + tuple(f'fixed{int(x)}' for x in FIXED)} for nm in MEM}
    pairs = {f'{a} -> {b}': dict(fwd=[], sym=[]) for a, b in PAIRS}
    tg_chain, tg_all = [], []
    for rep in range(R):
        S = scores(f, rep, files, tuned); lev, d0 = {}, {}
        for nm in [n for n, _, _ in vp.CHAIN] + ['F_sw_tuned']:
            d0[nm] = vp.default_point(S[nm], y)
        tc = min(d0[nm][0] for nm, _, _ in vp.CHAIN)          # paper's common base: min over the 7 chain members
        ta = min(tc, d0['F_sw_tuned'][0])                      # same, with F_sw_tuned added
        tg_chain.append(tc); tg_all.append(ta)
        for nm in MEM:
            Sm = S[nm]; beta, Bc, Nc, Qc = vp.exact_frontier(Sm, y); lv = vp.levels(Bc, Nc); lev[nm] = lv
            b0, n0 = d0[nm]; p = per[nm]
            p['base0'].append(b0); p['new0'].append(n0); p['ha0'].append(float(vp.ha(b0, n0)))
            p['maxHA'].append(float(vp.ha(Bc, Nc).max())); p['wn'].append(vp.within_new(Sm, y))
            p['n2b'].append(vp.new_to_base_mass(Sm, y)); p['ausuc'].append(vp.ausuc(Bc, Nc))
            p['common_chain'].append(float(vp.new_at_exact(lv, tc)[0])); p['common_all'].append(float(vp.new_at_exact(lv, ta)[0]))
            for x in FIXED:
                p[f'fixed{int(x)}'].append(float(vp.new_at_exact(lv, x)[0]))
        for a, b in PAIRS:
            k = f'{a} -> {b}'
            pairs[k]['fwd'].append(float(vp.new_at_exact(lev[b], d0[a][0])[0] - d0[a][1]))
            pairs[k]['sym'].append(float(d0[b][1] - vp.new_at_exact(lev[a], d0[b][0])[0]))
    return f, dict(per=per, pairs=pairs, tg_chain=tg_chain, tg_all=tg_all)


def main():
    t0 = time.time()
    with Pool(8) as p:
        got = dict(p.map(worker, FOLDS))
    fm = lambda v: vp.fold_mean(v)
    lvl = {nm: {k: [fm(got[f]['per'][nm][k])[0] for f in FOLDS] for k in got[0]['per'][nm]} for nm in MEM}
    nan = {nm: {k: [fm(got[f]['per'][nm][k])[1] for f in FOLDS] for k in got[0]['per'][nm]} for nm in MEM}
    levels = {nm: {k: dict(mean=float(np.nanmean(v)), per_fold=v, nan_repeats=int(sum(nan[nm][k])))
                   for k, v in lvl[nm].items()} for nm in MEM}
    comps = []
    for a, b in PAIRS:
        k = f'{a} -> {b}'
        fw = [fm(got[f]['pairs'][k]['fwd']) for f in FOLDS]; sy = [fm(got[f]['pairs'][k]['sym']) for f in FOLDS]
        diff = lambda key, scale=1.0: vp.summarize(scale * (np.array(lvl[b][key]) - np.array(lvl[a][key])),
                                                   [nan[a][key][i] + nan[b][key][i] for i in range(8)])
        comps.append(dict(pair=k, earlier=a, later=b,
                          default_new_diff=diff('new0'), default_base_diff=diff('base0'), default_HA_diff=diff('ha0'),
                          within_new_diff=diff('wn'), new_to_base_mass_diff=diff('n2b'), maxHA_diff=diff('maxHA'),
                          AUSUC_diff_fraction=diff('ausuc'), AUSUC_diff_points=diff('ausuc', 100.0),
                          matched_new_at_later_own_base=vp.summarize([x for x, _ in sy], [n for _, n in sy]),
                          matched_new_at_earlier_base=vp.summarize([x for x, _ in fw], [n for _, n in fw]),
                          common_base_chain_diff=diff('common_chain'), common_base_all_diff=diff('common_all'),
                          **{f'fixed_base_{int(x)}_diff': diff(f'fixed{int(x)}') for x in FIXED}))
    # reference checks against the published post hoc analysis (NCM -> F_sw)
    P = json.load(open(f'{vp.OUT}/posthoc.json'))
    st = next(s for s in P['R3_decomposition']['steps'] if s['step'] == 'binary NCM(aug) -> F_sw')
    ref = comps[2]
    checks = [vp.check('NCM -> F_sw at F_sw own base (exact sweep)', ref['matched_new_at_later_own_base']['mean'],
                       st['matched_new_later_minus_earlier_at_later_base']['mean'], 1e-9),
              vp.check('NCM -> F_sw at common base (chain target)', ref['common_base_chain_diff']['mean'],
                       st['matched_new_at_common_base_diff']['mean'], 1e-9),
              vp.check('NCM -> F_sw within-new', ref['within_new_diff']['mean'], st['within_new_diff']['mean'], 1e-9),
              vp.check('NCM -> F_sw AUSUC', ref['AUSUC_diff_fraction']['mean'], st['AUSUC_diff']['mean'], 1e-12)]
    out = dict(label='POST HOC (review_pubscope); oracle operating point for every matched-base figure (offset swept on '
                     'test scores); the rule configuration itself was chosen on base data only',
               settings=dict(K=5, case='step', test='test_30', shots='acquisition-distinct, aug', R=R, unit='fold',
                             ci='95% Nadeau-Bengio corrected t, rho0 0.125, df 7', units='points (AUSUC also as fraction)'),
               common_base_targets=dict(chain=[float(np.mean(got[f]['tg_chain'])) for f in FOLDS],
                                        chain_plus_tuned=[float(np.mean(got[f]['tg_all'])) for f in FOLDS]),
               levels=levels, comparisons=comps, tag=TAG, checks=checks, wall_s=time.time() - t0)
    json.dump(out, open(f'{D}/work/analysis_{TAG}.json', 'w'), indent=1, default=float)
    for c in comps:
        print(c['pair'])
        for k in ('default_new_diff', 'default_base_diff', 'within_new_diff', 'matched_new_at_later_own_base',
                  'common_base_chain_diff', 'common_base_all_diff', 'fixed_base_30_diff', 'fixed_base_36_diff', 'AUSUC_diff_points', 'maxHA_diff'):
            v = c[k]; print(f'   {k:32s} {v["mean"]!s:.8} {v["ci95"]} neg {v["n_neg"]} pos {v["n_pos"]} nanrep {v.get("nan_repeats_total")}')
    for nm in MEM:
        print(nm, {k: round(v['mean'], 3) for k, v in levels[nm].items()})
    print([ (c['check'], c['result']) for c in checks])


if __name__ == '__main__':
    main()
