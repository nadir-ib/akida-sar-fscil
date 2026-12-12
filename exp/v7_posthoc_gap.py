"""ADDENDUM V7-P2 (docs/paper/evidence/v7_posthoc_gap/ADDENDUM_V7_P2.md): analyses P2-1 .. P2-8 (P2-9 is not computed here).

POST HOC with respect to FROZEN_PROTOCOL_V7; host-only; reads the saved V7 artefacts (runs_v7/EOC_f*/...), the V7 summary,
the V7-M MSTAR run tree (runs_v7_addendum_mstar/MSTAR/{arms,host}/*.json) and calib.json written by
exp/v7_posthoc_gap_calib.py (P2-7 offsets set on base data only). No test image is read except through the saved score
matrices; no akida import; nothing is written outside docs/paper/evidence/v7_posthoc_gap/.
Helpers imported unchanged: v7_posthoc (exact_frontier, ausuc, default_point, brute, levels, new_at_exact, ha, fold_mean,
summarize = Nadeau-Bengio corrected t, rho0 = 0.125, df = 7), v7_aggregate, v7_common, v7_validate_fold.
Conventions (addendum §1): K = 5 step, acquisition shots, augmented presentation, test_30, exact tie credit, points;
fold value = mean over the repeats available; AUSUC in percent of the unit square.
Outputs: docs/paper/evidence/v7_posthoc_gap/gap.json, REPORT.md
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /usr/bin/python3 exp/v7_posthoc_gap.py"""
import os, sys, json, math, time, warnings
from multiprocessing import Pool
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc
import v7_aggregate as va
import v7_posthoc as vp
import v7_validate_fold as vf

REPO = vc.REPO
ROOT = f'{REPO}/runs_v7'
MROOT = f'{REPO}/runs_v7_addendum_mstar/MSTAR'
OUTD = f'{REPO}/docs/paper/evidence/v7_posthoc_gap'
SUMMARY = f'{REPO}/docs/paper/evidence/v7/summary_EOC.json'
POSTHOC = f'{REPO}/docs/paper/evidence/v7_posthoc/posthoc.json'
MSTAR_RES = f'{REPO}/docs/paper/evidence/v7_addendum/mstar/mstar_result.json'
NB, FOLDS, R = vp.NB, list(range(8)), 30
LABEL = 'ADDENDUM V7-P2: POST HOC with respect to FROZEN_PROTOCOL_V7; descriptive; host-only; saved V7 artefacts'
PAIRS1 = [('F', 'F_sw'), ('F1', 'F1_sw'), ('C10', 'C10_sw'), ('F_sw', 'F_sw_alt')]
HEADS = ['ncm', 'cl2n', 'teen', 'teen_default', 'binproto', 'slda', 'slda_default', 'slda_frozen', 'fecam',
         'fecam_default', 'ridge', 'ridge_default', 'ranpac', 'multiproto10', 'logreg', 'logreg_default', 'nn1',
         'ncm_cont', 'fecam_cont', 'fecam_cont_default']
TUNED_DEFAULT = [('teen', 'teen_default'), ('slda', 'slda_default'), ('fecam', 'fecam_default'),
                 ('fecam_cont', 'fecam_cont_default'), ('ridge', 'ridge_default'), ('logreg', 'logreg_default')]
BIN_CONT = [('ncm', 'ncm_cont'), ('fecam', 'fecam_cont'), ('fecam_default', 'fecam_cont_default')]
AGREE_PAIRS = [('chip', 'ncm'), ('ncm', 'logreg'), ('ncm', 'slda'), ('ncm', 'fecam_cont'), ('fecam_cont', 'logreg'),
               ('chip', 'logreg'), ('chip', 'fecam_cont')]
P27_LEARNERS = [('chip', 'arms/F_scores.npz', None, 'rule'), ('F_sw', 'arms/F_sw_scores.npz', None, 'rule'),
                ('ncm', 'host/host_aug_scores.npz', 'ncm', 'ncm'), ('ncm_cont', 'host/host_aug_scores.npz', 'ncm_cont', 'ncm_cont')]
P27_CONTRASTS = [('chip', 'ncm'), ('F_sw', 'ncm'), ('chip', 'ncm_cont'), ('F_sw', 'ncm_cont'), ('chip', 'F_sw')]


def S_of(z, rep, K, head=None):
    S = np.asarray(z[vf.score_key(rep, K, 'acq', head)], np.float64)
    if not np.all(np.isfinite(S)):
        raise RuntimeError('non-finite scores')
    return S


def frontier(S, y):
    beta, B, N, _ = vp.exact_frontier(S, y)
    return beta, B, N


def reps_in(z, K, head=None):
    out = []
    for k in z.keys():
        h, rest = (k.split('__') if '__' in k else (None, k))
        if h != head:
            continue
        r, kk, sm = rest.split('_')
        if kk == f'K{K}' and sm == 'acq':
            out.append(int(r[1:]))
    return sorted(out)


# ------------------------------------------------------------------ per-fold worker (score matrices)
def fold_worker(f):
    warnings.filterwarnings('ignore', 'Mean of empty slice')
    t0 = time.time()
    y = np.load(f'{ROOT}/EOC_f{f}/feat/f_clite.npz')['yte']
    arms = {a: np.load(f'{ROOT}/EOC_f{f}/arms/{a}_scores.npz') for a in ('F', 'F_sw', 'F_sw_alt', 'F1', 'F1_sw', 'C10', 'C10_sw')}
    host = np.load(f'{ROOT}/EOC_f{f}/host/host_aug_scores.npz')
    res = {}
    # P2-1 AUSUC chip - software (K5, K10; repeats both arms saved)
    p21 = {}
    for a, b in PAIRS1:
        for K in (5, 10):
            common = sorted(set(reps_in(arms[a], K)) & set(reps_in(arms[b], K)))
            d = [100 * (vp.ausuc(*frontier(S_of(arms[a], r, K), y)[1:]) - vp.ausuc(*frontier(S_of(arms[b], r, K), y)[1:]))
                 for r in common]
            p21[f'{a}-{b}|K{K}'] = dict(d=d, reps=common)
    res['p21_ausuc'] = p21
    # P2-2 / P2-4 / P2-7 test (K = 5, 30 repeats)
    cal = json.load(open(f'{OUTD}/calib.json'))['folds'][str(f)]
    p22 = {h: dict(ausuc=[], new_at_chip_base=[]) for h in HEADS}
    chip = dict(ausuc=[], base0=[], new0=[])
    p27 = {nm: dict(base=[], new=[], HA=[], base0=[], new0=[], HA0=[], maxHA=[], gap=[], gap0=[]) for nm, *_ in P27_LEARNERS}
    for r in range(R):
        Sc = S_of(arms['F'], r, 5); _, Bc, Nc = frontier(Sc, y)
        b0, n0 = vp.default_point(Sc, y)
        chip['ausuc'].append(100 * vp.ausuc(Bc, Nc)); chip['base0'].append(b0); chip['new0'].append(n0)
        for h in HEADS:
            _, Bh, Nh = frontier(S_of(host, r, 5, h), y)
            p22[h]['ausuc'].append(100 * vp.ausuc(Bh, Nh))
            p22[h]['new_at_chip_base'].append(float(vp.new_at_exact(vp.levels(Bh, Nh), b0)[0]))
        for nm, fp, head, cl in P27_LEARNERS:
            S = S_of(arms['F'] if fp == 'arms/F_scores.npz' else arms['F_sw'] if fp == 'arms/F_sw_scores.npz' else host, r, 5, head)
            bcal = cal[cl]['b']
            bb, nn = vp.brute(S, y, bcal); b_0, n_0 = vp.brute(S, y, 0.0)
            _, B, N = frontier(S, y); mx = float(vp.ha(B, N).max())
            hc, h0 = float(vp.ha(bb, nn)), float(vp.ha(b_0, n_0))
            for k, v in (('base', bb), ('new', nn), ('HA', hc), ('base0', b_0), ('new0', n_0), ('HA0', h0), ('maxHA', mx),
                         ('gap', mx - hc), ('gap0', mx - h0)):
                p27[nm][k].append(float(v))
    res['p22'] = p22; res['chip'] = chip; res['p27'] = p27
    # P2-3 structural check (K5_seq, s0 vs s5, F and F_sw)
    U = vc.C['N_TYPES'] * vc.C['NPC_F']; DIM = 2048; nbu = NB * vc.C['NPC_F']
    p23 = {}
    for arm in ('F', 'F_sw'):
        zw = np.load(f'{ROOT}/EOC_f{f}/arms/{arm}_weights.npz')
        reps = sorted({int(k.split('_')[0][1:]) for k in zw.keys() if '_K5_seq_s5' in k and not k.endswith('_TL')})
        rows = []
        for r in reps:
            k0, k5 = vf.weight_key(r, 5, 'seq', 0), vf.weight_key(r, 5, 'seq', 5)
            W0 = vc.unpack_weights(zw[k0], (DIM, U)); W5 = vc.unpack_weights(zw[k5], (DIM, U))
            ch = np.where((W0 != W5).any(0))[0]
            T0, T5 = np.asarray(zw[k0 + '_TL']), np.asarray(zw[k5 + '_TL'])
            cht = np.where(T0 != T5)[0]
            rows.append(dict(rep=r, n_changed_units=int(len(ch)), n_changed_base_units=int((ch < nbu).sum()),
                             changed_min=int(ch.min()) if len(ch) else None, changed_max=int(ch.max()) if len(ch) else None,
                             n_TL_changed=int(len(cht)), n_TL_changed_base=int((cht < nbu).sum()),
                             changed_units_subset_of_new=bool(np.all(ch >= nbu))))
        p23[arm] = rows
    res['p23'] = p23
    # P2-5 agreement on new-class rows, argmax (first index), repeats 0-9
    isn = y >= NB; cnt = {f'{a}-{b}': [0, 0] for a, b in AGREE_PAIRS}
    for r in range(10):
        pred = {'chip': np.argmax(S_of(arms['F'], r, 5)[isn], 1)}
        for h in ('ncm', 'logreg', 'slda', 'fecam_cont'):
            pred[h] = np.argmax(S_of(host, r, 5, h)[isn], 1)
        for a, b in AGREE_PAIRS:
            both = (pred[a] < NB) & (pred[b] < NB)
            cnt[f'{a}-{b}'][0] += int(both.sum()); cnt[f'{a}-{b}'][1] += int((both & (pred[a] == pred[b])).sum())
    res['p25'] = cnt
    return f, res, time.time() - t0


# ------------------------------------------------------------------ JSON-derived readouts
def load_runs(path):
    return json.load(open(path))['runs']


def seen(sess, head=None):
    t = sess['test30']
    return t[head] if head else t['seen']


def summ(v):
    return vp.summarize(v)


def ci_line(s, d=2):
    if s is None or s.get('mean') is None:
        return 'n/a'
    return f"{s['mean']:+.{d}f} [{s['ci95'][0]:+.{d}f}, {s['ci95'][1]:+.{d}f}]"


def p21_json():
    out = {}
    for a, b in PAIRS1:
        for K in (1, 5, 10):
            dn, db, nrep = [], [], []
            for f in FOLDS:
                ra = {(x['rep']): seen(x['sessions'][-1]) for x in load_runs(f'{ROOT}/EOC_f{f}/arms/{a}.json')
                      if x['K'] == K and x['mode'] == 'step' and x['shot_mode'] == 'acq'}
                rb = {(x['rep']): seen(x['sessions'][-1]) for x in load_runs(f'{ROOT}/EOC_f{f}/arms/{b}.json')
                      if x['K'] == K and x['mode'] == 'step' and x['shot_mode'] == 'acq'}
                com = sorted(set(ra) & set(rb)); nrep.append(len(com))
                dn.append(np.mean([100 * ra[r]['new']['exp'] for r in com]) - np.mean([100 * rb[r]['new']['exp'] for r in com]))
                db.append(np.mean([100 * ra[r]['base']['exp'] for r in com]) - np.mean([100 * rb[r]['base']['exp'] for r in com]))
            out[f'{a}-{b}|K{K}'] = dict(new=summ(dn), base=summ(db), n_common_repeats_per_fold=nrep,
                                        mean_abs_fold_diff_new=float(np.mean(np.abs(dn))))
    return out


def seq_table(arm_runs, head=None, n_sess=6):
    """Per-repeat per-session base, new, HA (points, exact tie credit) and argmax variants."""
    out = {}
    for x in arm_runs:
        if x['mode'] != 'seq' or x['K'] != 5:
            continue
        rows = []
        for s, ss in enumerate(x['sessions']):
            e = seen(ss, head)
            row = dict(base=100 * e['base']['exp'], base_am=100 * e['base']['argmax'])
            if s > 0:
                row.update(new=100 * e['new']['exp'], new_am=100 * e['new']['argmax'], HA_saved=100 * e['HA']['exp'],
                           HA_saved_am=100 * e['HA']['argmax'])
                row['HA'] = float(vp.ha(row['base'], row['new'])); row['HA_am'] = float(vp.ha(row['base_am'], row['new_am']))
            rows.append(row)
        assert len(rows) == n_sess
        out[x['rep']] = rows
    return out


def p28_atr():
    learners = {'chip': ('arms/F.json', None), 'F_sw': ('arms/F_sw.json', None), 'ncm': ('host/host_aug.json', 'ncm')}
    fold = {nm: dict(HA=[], AvgHA=[], base=[], new=[]) for nm in learners}
    maxdev = 0.0
    for f in FOLDS:
        T = {nm: seq_table(load_runs(f'{ROOT}/EOC_f{f}/{p}'), h) for nm, (p, h) in learners.items()}
        for nm, t in T.items():
            reps = sorted(t)
            HA = np.array([[t[r][s]['HA'] for s in range(1, 6)] for r in reps])
            maxdev = max(maxdev, max(abs(t[r][s]['HA'] - t[r][s]['HA_saved']) for r in reps for s in range(1, 6)))
            fold[nm]['HA'].append(HA.mean(0).tolist()); fold[nm]['AvgHA'].append(float(HA.mean(1).mean()))
            fold[nm]['base'].append(np.mean([[t[r][s]['base'] for s in range(6)] for r in reps], 0).tolist())
            fold[nm]['new'].append(np.mean([[t[r][s]['new'] for s in range(1, 6)] for r in reps], 0).tolist())
    out = dict(definition='HA_s = 2 base_s new_s / (base_s + new_s) per repeat (exact tie credit, points), s = 1..5; '
                          'Avg.HA = mean over s = 1..5 per repeat; fold value = mean over 30 repeats; table = mean over folds',
               max_abs_dev_HA_recomputed_vs_saved=maxdev, learners={})
    for nm in learners:
        out['learners'][nm] = dict(HA_per_session=np.mean(fold[nm]['HA'], 0).tolist(), AvgHA=float(np.mean(fold[nm]['AvgHA'])),
                                   base_per_session=np.mean(fold[nm]['base'], 0).tolist(),
                                   new_per_session=np.mean(fold[nm]['new'], 0).tolist(), AvgHA_per_fold=fold[nm]['AvgHA'])
    for a, b in (('chip', 'ncm'), ('F_sw', 'ncm'), ('chip', 'F_sw')):
        out[f'{a}-{b}'] = dict(AvgHA=summ(np.array(fold[a]['AvgHA']) - np.array(fold[b]['AvgHA'])),
                               HA_per_session=[summ(np.array(fold[a]['HA'])[:, s] - np.array(fold[b]['HA'])[:, s]) for s in range(5)])
    return out


def p28_mstar():
    learners = {'chip': (f'{MROOT}/arms/F.json', None), 'ncm': (f'{MROOT}/host/host_aug.json', 'ncm')}
    T = {nm: seq_table(load_runs(p), h, 7) for nm, (p, h) in learners.items()}
    out = dict(definition=('DTAC (Li et al. 2026, Remote Sens., local sources/Li2026_RemoteSens_DTAC.txt §5.3 Eq. 11 and '
                           'Table 4): HA = 2 Acc(base) Acc(inc) / (Acc(base) + Acc(inc)) per incremental session; no HA in '
                           'the base session; Avg.HA = mean over the incremental sessions (here sessions 1..6 = DTAC 2..7). '
                           'HA computed per trial, then mean over the 10 trials. Primary readout exact tie credit (V7-M); '
                           'argmax (top-1, first index) alongside, as DTAC reports top-1'),
               unit='trial (R = 10); interval = paired t over trials, shot/initialisation sampling only', learners={})
    reps = sorted(T['chip']); assert reps == sorted(T['ncm']) == list(range(10))
    av = {}
    for nm, t in T.items():
        for var, key in (('tie', 'HA'), ('argmax', 'HA_am')):
            HA = np.array([[t[r][s][key] for s in range(1, 7)] for r in reps])
            av[(nm, var)] = HA.mean(1)
            out['learners'].setdefault(nm, {})[var] = dict(HA_per_session_mean=HA.mean(0).tolist(), HA_per_session_sd=HA.std(0, ddof=1).tolist(),
                                                           AvgHA_mean=float(HA.mean(1).mean()), AvgHA_sd=float(HA.mean(1).std(ddof=1)),
                                                           final_HA_mean=float(HA[:, -1].mean()))
    for var in ('tie', 'argmax'):
        d = av[('chip', var)] - av[('ncm', var)]; n = len(d); se = d.std(ddof=1) / math.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
        out[f'chip-ncm_AvgHA_{var}'] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), ci95_trials=[float(d.mean() - tc * se), float(d.mean() + tc * se)], n=n)
    return out


# ------------------------------------------------------------------ main
def chk(name, got, want, tol, kind):
    ok = got is not None and want is not None and abs(got - want) <= tol
    return dict(check=name, kind=kind, recomputed=got, reference=want, tol=tol,
                abs_diff=None if got is None or want is None else abs(got - want), result='MATCH' if ok else 'MISMATCH')


def main():
    warnings.filterwarnings('ignore', 'Mean of empty slice')
    t0 = time.time()
    S = json.load(open(SUMMARY)); P = json.load(open(POSTHOC)); CAL = json.load(open(f'{OUTD}/calib.json'))
    assert CAL['n_mismatch'] == 0
    with Pool(8) as p:
        got = p.map(fold_worker, FOLDS)
    W = {f: r for f, r, _ in got}
    G = dict(label=LABEL, addendum='docs/paper/evidence/v7_posthoc_gap/ADDENDUM_V7_P2.md',
             conventions='K = 5 step acq aug test_30 unless stated; exact tie credit; points; fold = mean over repeats; '
                         '95% CI Nadeau-Bengio corrected t, rho0 = 0.125, df = 7 (v7_posthoc.summarize); AUSUC percent')
    fm = lambda v: vp.fold_mean(v)[0]
    # ---- P2-1
    p21 = p21_json()
    for key in p21:
        a_b, K = key.split('|')
        if K in ('K5', 'K10'):
            d = [fm(W[f]['p21_ausuc'][key]['d']) for f in FOLDS]
            p21[key]['ausuc'] = summ(d); p21[key]['ausuc_repeats_per_fold'] = [len(W[f]['p21_ausuc'][key]['reps']) for f in FOLDS]
        else:
            p21[key]['ausuc'] = None; p21[key]['ausuc_note'] = 'no K = 1 score matrices are saved (A16 saves K5 and K10 only)'
    G['P2_1'] = dict(rows=p21, F_sw_eps_registered=dict(mean_abs_F_sw_minus_F_sw_eps=S['hw_sw']['ref_sw_eps'],
                                                       source='summary_EOC.json hw_sw.ref_sw_eps (K = 5 step, new-class accuracy)'))
    # ---- P2-2
    chipA = [fm(W[f]['chip']['ausuc']) for f in FOLDS]; ncmA = [fm(W[f]['p22']['ncm']['ausuc']) for f in FOLDS]
    rows = {}
    for h in HEADS:
        A = [fm(W[f]['p22'][h]['ausuc']) for f in FOLDS]
        nab = [vp.fold_mean(np.array(W[f]['chip']['new0']) - np.array(W[f]['p22'][h]['new_at_chip_base'])) for f in FOLDS]
        rows[h] = dict(ausuc=float(np.mean(A)), ausuc_per_fold=A, minus_ncm=summ(np.array(A) - np.array(ncmA)),
                       chip_minus_head_ausuc=summ(np.array(chipA) - np.array(A)),
                       chip_minus_head_new_at_chip_base=vp.summarize([x[0] for x in nab], [x[1] for x in nab]))
    rows['chip (F)'] = dict(ausuc=float(np.mean(chipA)), ausuc_per_fold=chipA, minus_ncm=summ(np.array(chipA) - np.array(ncmA)))
    td = {f'{t}-{d}': summ(np.array(rows[t]['ausuc_per_fold']) - np.array(rows[d]['ausuc_per_fold'])) for t, d in TUNED_DEFAULT}
    G['P2_2'] = dict(K=5, n_repeats=30, rows=rows, tuned_minus_default_ausuc=td,
                     new_at_chip_base_definition='chip default new - head new on its exact frontier at the chip default base '
                                                 '(v7_posthoc.new_at_exact; NaN repeats outside the head frontier dropped and counted)')
    # ---- P2-3
    p23 = {}
    for arm in ('F', 'F_sw'):
        allr = [dict(fold=f, **r) for f in FOLDS for r in W[f]['p23'][arm]]
        p23[arm] = dict(n_fold_repeats=len(allr), n_with_any_base_unit_changed=sum(r['n_changed_base_units'] > 0 for r in allr),
                        n_with_any_base_TL_changed=sum(r['n_TL_changed_base'] > 0 for r in allr),
                        all_changed_units_in_new_range=all(r['changed_units_subset_of_new'] for r in allr),
                        changed_unit_index_range=[min(r['changed_min'] for r in allr if r['changed_min'] is not None),
                                                  max(r['changed_max'] for r in allr if r['changed_max'] is not None)],
                        n_changed_units_min_max=[min(r['n_changed_units'] for r in allr), max(r['n_changed_units'] for r in allr)],
                        per_repeat=allr)
    G['P2_3'] = dict(definition='K5_seq weights (2048 x 400, unpacked) and threshold_learning, session 0 vs session 5; '
                                'base units = 0..349 (class-major, NPC 10)', arms=p23)
    # ---- P2-4
    G['P2_4'] = {f'{b}-{c}': summ(np.array(rows[b]['ausuc_per_fold']) - np.array(rows[c]['ausuc_per_fold'])) for b, c in BIN_CONT}
    # ---- P2-5
    p25 = {}
    for a, b in AGREE_PAIRS:
        k = f'{a}-{b}'; per = [W[f]['p25'][k][1] / W[f]['p25'][k][0] for f in FOLDS]
        tot = [sum(W[f]['p25'][k][i] for f in FOLDS) for i in (0, 1)]
        p25[k] = dict(pooled=tot[1] / tot[0], fold_mean=float(np.mean(per)), per_fold=per, n_both_base=tot[0], n_same=tot[1])
    G['P2_5'] = dict(definition='new-class test rows; argmax over 40 classes (first index on ties); repeats 0-9; P(same base class | '
                                'both predicted a base class); pooled = ratio of counts over all folds and repeats', pairs=p25)
    # ---- P2-6
    G['P2_6'] = dict(post_run_MDE_deficit=S['post_run_power']['mde_deficit'], F_sw_eps=S['hw_sw']['ref_sw_eps'],
                     source='summary_EOC.json post_run_power.mde_deficit and hw_sw.ref_sw_eps; copied, no new computation')
    # ---- P2-7
    lev = {}
    for nm, *_ in P27_LEARNERS:
        lev[nm] = {k: [fm(W[f]['p27'][nm][k]) for f in FOLDS] for k in W[0]['p27'][nm]}
    con = {}
    for a, b in P27_CONTRASTS:
        con[f'{a}-{b}'] = {k: summ(np.array(lev[a][k]) - np.array(lev[b][k])) for k in ('new', 'HA', 'base', 'new0', 'HA0', 'base0')}
    offs = {cl: [CAL['folds'][str(f)][cl]['b'] for f in FOLDS] for cl in ('rule', 'ncm', 'ncm_cont')}

    def interp(s, what):
        lo, hi = s['ci95']
        if lo > 0 or hi < 0:
            return (f"with an offset set on base data alone, the chip was {'above' if s['mean'] > 0 else 'below'} binary NCM by "
                    f"{abs(s['mean']):.2f} points [{lo:+.2f}, {hi:+.2f}] in {what}")
        return f'{what}: not distinguishable ({ci_line(s)})'
    G['P2_7'] = dict(offsets_per_fold=offs, calib_mean_pseudo_HA={cl: [CAL['folds'][str(f)][cl]['mean_pseudo_HA'] for f in FOLDS] for cl in offs},
                     levels={nm: {k: dict(mean=float(np.mean(v)), per_fold=v) for k, v in d.items()} for nm, d in lev.items()},
                     contrasts=con,
                     primary=dict(new=con['chip-ncm']['new'], HA=con['chip-ncm']['HA'],
                                  interpretation=[interp(con['chip-ncm']['new'], 'new-class accuracy'), interp(con['chip-ncm']['HA'], 'HA')]),
                     definitions=dict(calibrated='b from calib.json (base data only), added to the 5 new-class columns of the '
                                                 'saved K5 step acq aug test_30 score matrix, repeats 0-29; v7_posthoc.brute',
                                      default='b = 0', gap='test-optimal HA on the exact frontier (oracle) minus HA at the offset'),
                     scale_caveat='pseudo split: 35 classes, plain shots; test: 40 classes, augmented presentation')
    # ---- P2-8
    G['P2_8'] = dict(ATRNet_STAR_K5_seq=p28_atr(), MSTAR_addendum=p28_mstar())
    # ---- reproduction checks
    C = []
    hw = p21['F-F_sw|K5']['new']
    C += [chk('F-F_sw K5 new mean vs summary hw_sw (exact)', hw['mean'], S['hw_sw']['mean_hw_minus_sw'], 1e-9, 'artefact'),
          chk('F-F_sw K5 new CI lo vs summary (exact)', hw['ci95'][0], S['hw_sw']['ci95'][0], 1e-9, 'artefact'),
          chk('F-F_sw K5 new CI hi vs summary (exact)', hw['ci95'][1], S['hw_sw']['ci95'][1], 1e-9, 'artefact'),
          chk('F-F_sw K5 new mean = -0.03 (manuscript)', round(hw['mean'], 2), -0.03, 1e-9, 'manuscript'),
          chk('F-F_sw K5 CI lo = -0.36 (manuscript)', round(hw['ci95'][0], 2), -0.36, 1e-9, 'manuscript'),
          chk('F-F_sw K5 CI hi = 0.30 (manuscript)', round(hw['ci95'][1], 2), 0.30, 1e-9, 'manuscript')]
    lf = P['AUSUC']['levels_fold_means']
    for h, nm, ms in (('ncm', 'binary NCM(aug)', 19.90), ('fecam_cont', 'FeCAM-cont(aug, tuned)', 20.52), ('cl2n', 'CL2N(aug)', 20.14),
                      ('teen', 'TEEN(aug, tuned)', 19.31), ('binproto', 'binary prototype(aug)', 19.40),
                      ('multiproto10', 'multiproto10(aug)', 19.14), ('ncm_cont', 'continuous NCM(aug)', None)):
        C.append(chk(f'AUSUC {h} vs posthoc.json (exact)', rows[h]['ausuc'], 100 * lf[nm], 1e-9, 'artefact'))
        if ms is not None:
            C.append(chk(f'AUSUC {h} = {ms} (manuscript)', round(rows[h]['ausuc'], 2), ms, 1e-9, 'manuscript'))
    C += [chk('AUSUC chip vs posthoc.json (exact)', rows['chip (F)']['ausuc'], 100 * lf['F chip'], 1e-9, 'artefact'),
          chk('AUSUC chip = 18.06 (manuscript)', round(rows['chip (F)']['ausuc'], 2), 18.06, 1e-9, 'manuscript'),
          chk('AUSUC chip - NCM = -1.83 (manuscript)', round(rows['chip (F)']['minus_ncm']['mean'], 2), -1.83, 1e-9, 'manuscript')]
    fq = S['five_q']['F_minus_ncm_aug']['AvgHA']; a8 = G['P2_8']['ATRNet_STAR_K5_seq']['chip-ncm']['AvgHA']
    C += [chk('Avg.HA chip - NCM (5q) mean vs summary five_q (exact)', a8['mean'], fq['mean'], 1e-9, 'artefact'),
          chk('Avg.HA chip - NCM (5q) CI lo vs summary five_q (exact)', a8['ci95'][0], fq['lo'], 1e-9, 'artefact'),
          chk('Avg.HA chip - NCM (5q) CI hi vs summary five_q (exact)', a8['ci95'][1], fq['hi'], 1e-9, 'artefact'),
          chk('Avg.HA chip (5q) vs summary five_q F (exact)', G['P2_8']['ATRNet_STAR_K5_seq']['learners']['chip']['AvgHA'], S['five_q']['F']['AvgHA'], 1e-9, 'artefact'),
          chk('Avg.HA chip - NCM = -0.98 [-2.86, 0.90] (manuscript/additions), mean', round(a8['mean'], 2), -0.98, 1e-9, 'manuscript')]
    M = json.load(open(MSTAR_RES))['tables']
    C += [chk('MSTAR chip final-session HA vs mstar_result F.final_HA (exact)', G['P2_8']['MSTAR_addendum']['learners']['chip']['tie']['final_HA_mean'], M['F']['final_HA']['mean'], 1e-9, 'artefact'),
          chk('MSTAR NCM final-session HA vs mstar_result host_aug:ncm.final_HA (exact)', G['P2_8']['MSTAR_addendum']['learners']['ncm']['tie']['final_HA_mean'], M['host_aug:ncm']['final_HA']['mean'], 1e-9, 'artefact'),
          chk('P2-6 MDE = 3.12 points (summary)', round(S['post_run_power']['mde_deficit']['MDE_points'], 2), 3.12, 1e-9, 'artefact'),
          chk('P2-6 F_sw_eps = 0.016 (summary)', round(S['hw_sw']['ref_sw_eps'], 3), 0.016, 1e-9, 'artefact')]
    # audit cross-checks (METHODS_GAPS.md; non-manuscript, rounded to the audit's precision)
    A = []
    aud21 = {'F-F_sw|K1': -0.10, 'F-F_sw|K10': -0.37, 'F1-F1_sw|K1': -0.18, 'F1-F1_sw|K5': -0.15, 'F1-F1_sw|K10': -0.09,
             'C10-C10_sw|K1': -0.13, 'C10-C10_sw|K5': -0.84, 'C10-C10_sw|K10': -0.86, 'F_sw-F_sw_alt|K1': 0.02,
             'F_sw-F_sw_alt|K5': -0.04, 'F_sw-F_sw_alt|K10': -0.05}
    for k, v in aud21.items():
        A.append(chk(f'P2-1 {k} new (audit)', round(p21[k]['new']['mean'], 2), v, 1e-9, 'audit'))
    A += [chk('P2-1 C10 AUSUC K5 (audit +0.09)', round(p21['C10-C10_sw|K5']['ausuc']['mean'], 2), 0.09, 1e-9, 'audit'),
          chk('P2-1 C10 AUSUC K10 (audit +0.09)', round(p21['C10-C10_sw|K10']['ausuc']['mean'], 2), 0.09, 1e-9, 'audit')]
    for h, v in (('fecam_cont_default', 21.16), ('slda', 20.96), ('slda_frozen', 20.92), ('fecam_default', 20.81), ('fecam', 20.37),
                 ('slda_default', 17.79), ('ridge', 17.97), ('ridge_default', 16.79), ('ranpac', 15.37), ('logreg', 20.18),
                 ('logreg_default', 20.12), ('nn1', 18.72), ('teen_default', 19.62)):
        A.append(chk(f'P2-2 AUSUC {h} (audit)', round(rows[h]['ausuc'], 2), v, 1e-9, 'audit'))
    A += [chk('P2-2 fecam default-tuned (audit +0.45)', round(-td['fecam-fecam_default']['mean'], 2), 0.45, 1e-9, 'audit'),
          chk('P2-2 fecam_cont default-tuned (audit +0.65)', round(-td['fecam_cont-fecam_cont_default']['mean'], 2), 0.65, 1e-9, 'audit'),
          chk('P2-4 ncm bin-cont (audit +0.11)', round(G['P2_4']['ncm-ncm_cont']['mean'], 2), 0.11, 1e-9, 'audit'),
          chk('P2-4 fecam bin-cont (audit -0.15)', round(G['P2_4']['fecam-fecam_cont']['mean'], 2), -0.15, 1e-9, 'audit'),
          chk('P2-4 fecam_default bin-cont (audit -0.35)', round(G['P2_4']['fecam_default-fecam_cont_default']['mean'], 2), -0.35, 1e-9, 'audit')]
    for k, v in (('ncm-logreg', 0.84), ('ncm-slda', 0.89), ('ncm-fecam_cont', 0.84), ('fecam_cont-logreg', 0.82),
                 ('chip-logreg', 0.71), ('chip-fecam_cont', 0.72)):
        A.append(chk(f'P2-5 {k} pooled (audit)', round(p25[k]['pooled'], 2), v, 1e-9, 'audit'))
    G['reproduction_checks'] = C; G['audit_crosschecks'] = A
    G['n_mismatch_reproduction'] = sum(c['result'] != 'MATCH' for c in C)
    G['n_mismatch_audit'] = sum(c['result'] != 'MATCH' for c in A)
    G['runtime_s'] = time.time() - t0
    va.write_strict(f'{OUTD}/gap.json', G)
    report(G, CAL)
    print('reproduction mismatches:', G['n_mismatch_reproduction'], ' audit mismatches:', G['n_mismatch_audit'])
    for c in C + A:
        if c['result'] != 'MATCH':
            print('MISMATCH', c)


# ------------------------------------------------------------------ REPORT.md
def report(G, CAL):
    L = ['# ADDENDUM V7-P2: results (POST HOC)', '',
         'Generated by `exp/v7_posthoc_gap.py` (and `exp/v7_posthoc_gap_calib.py` for the P2-7 offsets) from the saved V7 '
         'artefacts. Spec: `ADDENDUM_V7_P2.md` (frozen, FREEZE_P2.sha256). All analyses are post hoc and descriptive. '
         'Points, exact tie credit, K = 5 step acq aug test_30 unless stated; fold = mean over repeats; 95% CI = '
         'Nadeau-Bengio corrected t (rho0 = 0.125, df = 7); "neg/pos" = folds with that sign. AUSUC in % of the unit square.', '',
         '## 0 Reproduction checks', '',
         f"Reproduction mismatches: **{G['n_mismatch_reproduction']}**. Audit cross-check mismatches: **{G['n_mismatch_audit']}**. "
         f"Calibration checks (rule pseudo-HA at b = 0 vs rule_sweep_grid.json, 8 folds): **{CAL['n_mismatch']}** mismatches.", '',
         '| Check | Kind | Recomputed | Reference | Result |', '|---|---|---|---|---|']
    for c in G['reproduction_checks'] + G['audit_crosschecks']:
        L.append(f"| {c['check']} | {c['kind']} | {c['recomputed']:.6g} | {c['reference']:.6g} | {c['result']} |")
    # P2-1
    L += ['', '## P2-1 Chip minus software twin', '', '| Pair | K | new (default units) | neg/pos | base | AUSUC | reps/fold |',
          '|---|---|---|---|---|---|---|']
    for k, v in G['P2_1']['rows'].items():
        a, K = k.split('|')
        L.append(f"| {a} | {K[1:]} | {ci_line(v['new'])} | {v['new']['n_neg']}/{v['new']['n_pos']} | {ci_line(v['base'])} | "
                 f"{ci_line(v['ausuc']) if v['ausuc'] else 'not saved'} | {v['n_common_repeats_per_fold'][0]} |")
    L += ['', f"F_sw_eps (registered numerical control, mean |F_sw - F_sw_eps|, K5 new): {G['P2_1']['F_sw_eps_registered']['mean_abs_F_sw_minus_F_sw_eps']:.4f} points."]
    # P2-2
    L += ['', '## P2-2 AUSUC of every saved host head (K = 5, 30 repeats)', '',
          '| Head | AUSUC | head - NCM | chip - head (AUSUC) | chip - head, new at chip base | NaN reps |', '|---|---|---|---|---|---|']
    rows = G['P2_2']['rows']
    for h in sorted(rows, key=lambda h: -rows[h]['ausuc']):
        r = rows[h]
        if h == 'chip (F)':
            L.append(f"| **chip (F)** | {r['ausuc']:.2f} | {ci_line(r['minus_ncm'])} | — | — | — |"); continue
        nan = r['chip_minus_head_new_at_chip_base'].get('nan_repeats_total', 0)
        L.append(f"| {h} | {r['ausuc']:.2f} | {ci_line(r['minus_ncm'])} ({r['minus_ncm']['n_pos']}/8 >0) | {ci_line(r['chip_minus_head_ausuc'])} | "
                 f"{ci_line(r['chip_minus_head_new_at_chip_base'])} | {nan} |")
    L += ['', 'Tuned minus literature default (AUSUC):', '', '| Head | tuned - default | neg/pos |', '|---|---|---|']
    for k, v in G['P2_2']['tuned_minus_default_ausuc'].items():
        L.append(f"| {k} | {ci_line(v)} | {v['n_neg']}/{v['n_pos']} |")
    # P2-3
    L += ['', '## P2-3 Base units do not change (K5_seq, session 0 vs 5)', '', '| Arm | fold-repeats | with any base unit changed | with base threshold changed | changed unit range | changed units per repeat |', '|---|---|---|---|---|---|']
    for arm, v in G['P2_3']['arms'].items():
        L.append(f"| {arm} | {v['n_fold_repeats']} | {v['n_with_any_base_unit_changed']} | {v['n_with_any_base_TL_changed']} | "
                 f"{v['changed_unit_index_range'][0]}–{v['changed_unit_index_range'][1]} | {v['n_changed_units_min_max'][0]}–{v['n_changed_units_min_max'][1]} |")
    # P2-4
    L += ['', '## P2-4 Binarisation across heads: AUSUC(binary) - AUSUC(continuous)', '', '| Pair | difference | neg/pos |', '|---|---|---|']
    for k, v in G['P2_4'].items():
        L.append(f"| {k} | {ci_line(v)} | {v['n_neg']}/{v['n_pos']} |")
    # P2-5
    L += ['', '## P2-5 Error agreement on new-class rows (argmax, repeats 0-9)', '', '| Pair | P(same base | both base), pooled | fold mean | n both base |', '|---|---|---|---|']
    for k, v in G['P2_5']['pairs'].items():
        L.append(f"| {k} | {v['pooled']:.3f} | {v['fold_mean']:.3f} | {v['n_both_base']} |")
    # P2-6
    m = G['P2_6']['post_run_MDE_deficit']
    L += ['', '## P2-6 Registered outputs (copied from summary_EOC.json)', '',
          f"- Post-run minimum detectable effect of the deficit test: {m['MDE_points']:.2f} points (theta at 80% power {m['theta_at_80pct']:.3f}; rule: {m['rule']}).",
          f"- F_sw_eps: mean |F_sw - F_sw_eps| = {G['P2_6']['F_sw_eps']:.4f} points."]
    # P2-7
    p = G['P2_7']
    L += ['', '## P2-7 Deployable operating point: offset set on base data only (PRIMARY)', '',
          'Offsets b per fold (calib.json; rule b applies to both chip and F_sw):', '', '| Fold | rule (chip, F_sw) | binary NCM | continuous NCM |', '|---|---|---|---|']
    for f in FOLDS:
        L.append(f"| {f} | {p['offsets_per_fold']['rule'][f]:g} | {p['offsets_per_fold']['ncm'][f]:.5f} | {p['offsets_per_fold']['ncm_cont'][f]:.5f} |")
    L += ['', 'Levels (mean over folds):', '', '| Learner | base (cal) | new (cal) | HA (cal) | base (b=0) | new (b=0) | HA (b=0) | oracle max HA | gap cal | gap b=0 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for nm, d in p['levels'].items():
        L.append('| ' + nm + ' | ' + ' | '.join(f"{d[k]['mean']:.2f}" for k in ('base', 'new', 'HA', 'base0', 'new0', 'HA0', 'maxHA', 'gap', 'gap0')) + ' |')
    L += ['', 'Contrasts:', '', '| Contrast | new (cal) | HA (cal) | base (cal) | new (b=0) | HA (b=0) | base (b=0) |', '|---|---|---|---|---|---|---|']
    for k, d in p['contrasts'].items():
        L.append(f"| {k} | " + ' | '.join(f"{ci_line(d[x])} ({d[x]['n_neg']}/{d[x]['n_pos']})" for x in ('new', 'HA', 'base', 'new0', 'HA0', 'base0')) + ' |')
    L += ['', '**Primary readout (fixed interpretation rule):**', ''] + [f'- {s}.' for s in p['primary']['interpretation']]
    L += ['', f"Scale caveat (stated in advance): {p['scale_caveat']}."]
    # P2-8
    a = G['P2_8']['ATRNet_STAR_K5_seq']
    L += ['', '## P2-8 Harmonic accuracy per session', '', '### ATRNet-STAR, K5_seq (30 repeats x 8 folds)', '',
          '| Learner | HA s1 | s2 | s3 | s4 | s5 | Avg.HA |', '|---|---|---|---|---|---|---|']
    for nm, d in a['learners'].items():
        L.append(f'| {nm} | ' + ' | '.join(f'{x:.2f}' for x in d['HA_per_session_mean' if 'HA_per_session_mean' in d else 'HA_per_session']) + f" | {d['AvgHA']:.2f} |")
    for k in ('chip-ncm', 'F_sw-ncm', 'chip-F_sw'):
        L.append(f"| {k} | " + ' | '.join(ci_line(s) for s in a[k]['HA_per_session']) + f" | {ci_line(a[k]['AvgHA'])} |")
    ms = G['P2_8']['MSTAR_addendum']
    L += ['', '### MSTAR addendum (V7-M, R = 10 trials, sessions 1-6 = DTAC sessions 2-7)', '', ms['definition'] + '.', '',
          '| Learner | readout | HA s1 | s2 | s3 | s4 | s5 | s6 | Avg.HA (SD) |', '|---|---|---|---|---|---|---|---|---|']
    for nm, d in ms['learners'].items():
        for var in ('tie', 'argmax'):
            e = d[var]
            L.append(f'| {nm} | {var} | ' + ' | '.join(f'{x:.2f}' for x in e['HA_per_session_mean']) + f" | {e['AvgHA_mean']:.2f} ({e['AvgHA_sd']:.2f}) |")
    for var in ('tie', 'argmax'):
        e = ms[f'chip-ncm_AvgHA_{var}']
        L.append(f"\nchip - NCM Avg.HA ({var}): {e['mean']:+.2f} [{e['ci95_trials'][0]:+.2f}, {e['ci95_trials'][1]:+.2f}] (paired t over 10 trials; shot/initialisation sampling only).")
    L += ['', '## DECISIONS (readings of the spec where it was silent or ambiguous)', ''] + [f'- {d}' for d in DECISIONS]
    open(f'{OUTD}/REPORT.md', 'w').write('\n'.join(L) + '\n')


DECISIONS = [
    'Interpreter: the calibration script needs the akida package, which exists only in /home/umut/DEV/neuromorphic/venv '
    '(akida 2.19.3, numpy 2.1.3); /usr/bin/python3 has no akida. exp/v7_posthoc_gap_calib.py was therefore run with that venv '
    '(software backend; rule_core.build_sw asserts no device), and exp/v7_posthoc_gap.py with /usr/bin/python3. Both pinned '
    'with taskset -c 0-3,6-31 as in the earlier V7 post hoc scripts.',
    'P2-1: no K = 1 score matrices are saved (A16 saves K5 and K10 only), so the AUSUC column is K5 and K10 only. The yardstick '
    '(F_sw, F_sw_alt) is reported as a signed difference with CI, like the other pairs. Repeats: 30 per fold for F/F1/F_sw_alt '
    'pairs, 10 for C10.',
    'P2-2: "every head and setting" read as every head key (tuned and literature-default variants) in host_aug_scores.npz at '
    'K = 5 (addendum §1 default); K10 not tabulated. "chip - head, new at chip base" = chip default new minus the head\'s new '
    'on its exact frontier at the chip\'s default base of the same repeat (v7_posthoc.new_at_exact); no NaN repeats occurred.',
    'P2-3: weights (unpacked 2048 x 400) and threshold_learning compared between session 0 and session 5 of K5_seq; base units '
    '= indices 0..349 (class-major, NPC 10).',
    'P2-5: pooled ratio of counts over 8 folds x 10 repeats is the headline; fold mean given alongside. Audit cross-check '
    'chip-fecam_cont: 0.713 pooled / 0.714 fold mean / 0.715 mean of per-repeat ratios vs the audit\'s 0.72 (the audit value '
    'presumably rounded 0.715 upwards; not a manuscript number). All other P2-5 audit values match.',
    'P2-7: pseudo-split binary/continuous NCM built with host_baselines_v7 Ctx/Sess/NCM (pseudo-base means from all pseudo-base '
    'training rows, pseudo-new means from the 5 shots, cosine). Continuous NCM uses c_cont.npz Ctr/Cva (Cva exists, so it is '
    'kept). HA in the criterion = v7_posthoc.ha of v7_posthoc.brute (base, new) in points with nb = 30; ties compared by exact '
    'float equality of the mean pseudo-HA. Secondary contrasts reported: F_sw - binary NCM, chip - continuous NCM, F_sw - '
    'continuous NCM and chip - F_sw (both share the rule offset).',
    'P2-8 (ATRNet-STAR): HA recomputed from saved base/new (exact tie credit) and checked against the saved HA field. MSTAR: '
    'trial = unit (R = 10), per-trial HA then mean; intervals are paired t over trials as in ADDENDUM_V7_M; tie-credit primary, '
    'argmax (top-1, first index) alongside for comparability with DTAC Table 4. F_sw is not tabulated for MSTAR (the addendum '
    'names chip and NCM only).',
]


if __name__ == '__main__':
    main()
