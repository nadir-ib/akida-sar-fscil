"""VERIFIER: P2-1, P2-2, P2-3, P2-4, P2-5, P2-6 (F_sw_eps), P2-8. Own AUSUC (sorted-cumsum frontier, trapezoid), own NB CI;
imports only v7_common (unpack_weights, potentials, group_scores, sessions_for) and v7_posthoc (levels, new_at_exact,
exact_frontier/ausuc for a cross-check). Writes vp_rest_result.json. Run: CUDA_VISIBLE_DEVICES=-1 /usr/bin/python3 vp_rest.py"""
import os, sys, json, math
import numpy as np
from scipy import stats
from multiprocessing import Pool
REPO = '/home/umut/DEV/Radar-Classification'; RUNS = f'{REPO}/runs_v7'
sys.path.insert(0, f'{REPO}/exp')
import v7_common as vc
import v7_posthoc as vp
D = os.path.dirname(os.path.abspath(__file__)); NB = 35
HEADS = ['ncm', 'cl2n', 'teen', 'teen_default', 'binproto', 'slda', 'slda_default', 'slda_frozen', 'fecam', 'fecam_default',
         'ridge', 'ridge_default', 'ranpac', 'multiproto10', 'logreg', 'logreg_default', 'nn1', 'ncm_cont', 'fecam_cont', 'fecam_cont_default']


def frontier(S, y, nb=NB):
    """own exact frontier: rows sorted by t = max base - max new; vertices at every distinct t (shared tie credit) and
    in every open interval. Returns base, new (points) in increasing-b order."""
    S = np.asarray(S, np.float64); isb = y < nb; i = np.arange(len(y))
    mb, mn = S[:, :nb].max(1), S[:, nb:].max(1); kb = (S[:, :nb] == mb[:, None]).sum(1); kn = (S[:, nb:] == mn[:, None]).sum(1)
    sy = S[i, y]; okb = isb & (sy == mb); okn = ~isb & (sy == mn); t = mb - mn
    T = np.unique(t); o = np.argsort(t, kind='stable'); ts = t[o]
    cs = lambda v: np.concatenate([[0.0], np.cumsum(v[o])])
    cob, cobt = cs(np.where(okb, 1 / kb, 0)), cs(np.where(okb, 1 / (kb + kn), 0))
    con, cont = cs(np.where(okn, 1 / kn, 0)), cs(np.where(okn, 1 / (kb + kn), 0))
    B = np.concatenate([[T[0] - 1], np.ravel(np.column_stack([T, np.append((T[:-1] + T[1:]) / 2, T[-1] + 1)]))])
    lo = np.searchsorted(ts, B, 'left'); hi = np.searchsorted(ts, B, 'right')
    base = 100 * ((cob[-1] - cob[hi]) + (cobt[hi] - cobt[lo])) / isb.sum(); new = 100 * (con[lo] + (cont[hi] - cont[lo])) / (~isb).sum()
    return base, new


def ausuc(base, new):
    x = base[::-1] / 100; yv = new[::-1] / 100
    return 100 * float(np.sum(np.diff(x) * (yv[1:] + yv[:-1]) / 2))


def default(S, y, nb=NB):
    S = np.asarray(S, np.float64); ism = S == S.max(1, keepdims=True); cr = ism[np.arange(len(y)), y] / ism.sum(1)
    return 100 * cr[y < nb].mean(), 100 * cr[y >= nb].mean()


def nb_ci(d, rho0=0.125):
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) * math.sqrt(1 / n + rho0 / (1 - rho0)); tc = stats.t.ppf(0.975, n - 1)
    return dict(mean=float(d.mean()), lo=float(d.mean() - tc * se), hi=float(d.mean() + tc * se), neg=int((d < 0).sum()), pos=int((d > 0).sum()), n=n)


def keys_reps(z, K, pre=''):
    return sorted(int(k[len(pre):].split('_')[0][1:]) for k in z.files if k.startswith(pre + 'r') and k.endswith(f'_K{K}_acq')
                  and (pre or '__' not in k))


def fold(f):
    y = np.load(f'{RUNS}/EOC_f{f}/feat/f_clite.npz')['yte']
    A = {a: np.load(f'{RUNS}/EOC_f{f}/arms/{a}_scores.npz') for a in ('F', 'F_sw', 'F_sw_alt', 'F_sw_eps', 'F1', 'F1_sw', 'C10', 'C10_sw')}
    H = np.load(f'{RUNS}/EOC_f{f}/host/host_aug_scores.npz')
    out = {}
    # P2-2 / P2-4 (K5, 30 reps)
    au = {h: [] for h in HEADS + ['chip']}; nab = {h: [] for h in HEADS}; xchk = 0.0
    for r in range(30):
        Sc = A['F'][f'r{r}_K5_acq']; b0, n0 = default(Sc, y); bc, nc = frontier(Sc, y); au['chip'].append(ausuc(bc, nc))
        for h in HEADS:
            S = H[f'{h}__r{r}_K5_acq']; bh, nh = frontier(S, y); au[h].append(ausuc(bh, nh))
            nab[h].append(n0 - float(vp.new_at_exact(vp.levels(bh, nh), b0)[0]))
        if r == 0:   # cross-check own AUSUC against the frozen helper on one repeat
            for S in [Sc] + [H[f'{h}__r0_K5_acq'] for h in HEADS]:
                _, B_, N_, _ = vp.exact_frontier(S, y); bb, nn = frontier(S, y); xchk = max(xchk, abs(100 * vp.ausuc(B_, N_) - ausuc(bb, nn)))
    out['ausuc'] = {h: float(np.mean(v)) for h, v in au.items()}
    out['nab'] = {h: (float(np.nanmean(v)), int(np.isnan(v).sum())) for h, v in nab.items()}
    out['ausuc_xchk_maxdev'] = xchk
    # P2-1 from score matrices: new/base default and AUSUC, K5/K10; reps both saved
    p21 = {}
    for a, b in (('F', 'F_sw'), ('F1', 'F1_sw'), ('C10', 'C10_sw'), ('F_sw', 'F_sw_alt'), ('F_sw', 'F_sw_eps')):
        for K in (5, 10):
            com = sorted(set(keys_reps(A[a], K)) & set(keys_reps(A[b], K))); dn, db, da = [], [], []
            for r in com:
                Sa, Sb = A[a][f'r{r}_K{K}_acq'], A[b][f'r{r}_K{K}_acq']
                (ba, na), (bb, nb_) = default(Sa, y), default(Sb, y)
                dn.append(na - nb_); db.append(ba - bb); da.append(ausuc(*frontier(Sa, y)) - ausuc(*frontier(Sb, y)))
            p21[f'{a}-{b}|K{K}'] = dict(new=float(np.mean(dn)) if dn else None, base=float(np.mean(db)) if db else None,
                                        ausuc=float(np.mean(da)) if da else None, n=len(com),
                                        absnew_rep=float(np.mean(np.abs(dn))) if dn else None)
    out['p21_sc'] = p21
    # P2-1 from JSON (K1/5/10 default units)
    def jrun(arm):
        return {(x['K'], x['rep']): x['sessions'][-1]['test30']['seen'] for x in json.load(open(f'{RUNS}/EOC_f{f}/arms/{arm}.json'))['runs']
                if x['mode'] == 'step' and x['shot_mode'] == 'acq'}
    J = {a: jrun(a) for a in ('F', 'F_sw', 'F_sw_alt', 'F_sw_eps', 'F1', 'F1_sw', 'C10', 'C10_sw')}
    p21j = {}
    for a, b in (('F', 'F_sw'), ('F1', 'F1_sw'), ('C10', 'C10_sw'), ('F_sw', 'F_sw_alt'), ('F_sw', 'F_sw_eps')):
        for K in (1, 5, 10):
            com = sorted(set(k for k in J[a] if k[0] == K) & set(k for k in J[b] if k[0] == K))
            if not com: continue
            p21j[f'{a}-{b}|K{K}'] = dict(new=float(np.mean([100 * J[a][k]['new']['exp'] for k in com]) - np.mean([100 * J[b][k]['new']['exp'] for k in com])),
                                         base=float(np.mean([100 * J[a][k]['base']['exp'] for k in com]) - np.mean([100 * J[b][k]['base']['exp'] for k in com])),
                                         n=len(com))
    out['p21_json'] = p21j
    # P2-3
    p23 = {}
    for arm in ('F', 'F_sw'):
        zw = np.load(f'{RUNS}/EOC_f{f}/arms/{arm}_weights.npz'); reps = sorted({int(k.split('_')[0][1:]) for k in zw.files if k.endswith('_K5_seq_s5')})
        rows = []
        for r in reps:
            W0 = vc.unpack_weights(zw[f'r{r}_K5_seq_s0'], (2048, 400)); W5 = vc.unpack_weights(zw[f'r{r}_K5_seq_s5'], (2048, 400))
            ch = np.where((np.asarray(W0) != np.asarray(W5)).any(0))[0]
            T0, T5 = np.asarray(zw[f'r{r}_K5_seq_s0_TL']).ravel(), np.asarray(zw[f'r{r}_K5_seq_s5_TL']).ravel()
            rows.append(dict(n_ch=int(len(ch)), n_ch_base=int((ch < 350).sum()), mn=int(ch.min()) if len(ch) else -1,
                             mx=int(ch.max()) if len(ch) else -1, tl_base=int((T0[:350] != T5[:350]).sum()), w0_shape=list(np.asarray(W0).shape)))
        p23[arm] = rows
    out['p23'] = p23
    # P2-5
    isn = y >= NB; pairs = [('chip', 'ncm'), ('ncm', 'logreg'), ('ncm', 'slda'), ('ncm', 'fecam_cont'), ('fecam_cont', 'logreg'), ('chip', 'logreg'), ('chip', 'fecam_cont')]
    cnt = {f'{a}-{b}': [0, 0] for a, b in pairs}
    for r in range(10):
        P = {'chip': np.asarray(A['F'][f'r{r}_K5_acq'], np.float64)[isn].argmax(1)}
        for h in ('ncm', 'logreg', 'slda', 'fecam_cont'): P[h] = np.asarray(H[f'{h}__r{r}_K5_acq'], np.float64)[isn].argmax(1)
        for a, b in pairs:
            bo = (P[a] < NB) & (P[b] < NB); cnt[f'{a}-{b}'][0] += int(bo.sum()); cnt[f'{a}-{b}'][1] += int((bo & (P[a] == P[b])).sum())
    out['p25'] = cnt
    # P2-8 spot check: chip per-session HA recomputed from saved K5_seq weights (reps 0-1) vs JSON
    if f in (0, 5):
        Fte = np.load(f'{RUNS}/EOC_f{f}/feat/f_clite.npz')['Fte']; zw = np.load(f'{RUNS}/EOC_f{f}/arms/F_weights.npz')
        runs = {x['rep']: x for x in json.load(open(f'{RUNS}/EOC_f{f}/arms/F.json'))['runs'] if x['mode'] == 'seq' and x['K'] == 5}
        seed = json.load(open(f'{RUNS}/EOC_f{f}/feat/f_clite.json'))['seed']; dev = 0.0; nchk = 0
        for r in (0, 1):
            sess = vc.sessions_for('seq', seed, r, list(range(NB, 40)))
            for s in range(1, 6):
                W = vc.unpack_weights(zw[f'r{r}_K5_seq_s{s}'], (2048, 400)); seen = list(range(NB)) + [c for ss in sess[:s] for c in ss]
                S = vc.group_scores(vc.potentials(Fte, np.asarray(W)), 40, 10, seen)
                keep = np.isin(y, seen); Sk = S[keep][:, seen]; yk = np.array([seen.index(c) for c in y[keep]])
                ism = Sk == Sk.max(1, keepdims=True); cr = ism[np.arange(len(yk)), yk] / ism.sum(1); isb = y[keep] < NB
                b, n = 100 * cr[isb].mean(), 100 * cr[~isb].mean(); e = runs[r]['sessions'][s]['test30']['seen']
                dev = max(dev, abs(b - 100 * e['base']['exp']), abs(n - 100 * e['new']['exp'])); nchk += 1
        out['p28_weight_spotcheck'] = dict(max_dev=dev, n_sessions=nchk)
    return f, out


def seqHA(path, head=None, nsess=6):
    res = {}
    for x in json.load(open(path))['runs']:
        if x['mode'] != 'seq' or x['K'] != 5: continue
        ss = x['sessions']; assert len(ss) == nsess
        row = []
        for s in range(1, nsess):
            e = ss[s]['test30'][head] if head else ss[s]['test30']['seen']
            for k in ('exp', 'argmax'):
                pass
            b, n = 100 * e['base']['exp'], 100 * e['new']['exp']; ba, na = 100 * e['base']['argmax'], 100 * e['new']['argmax']
            row.append((2 * b * n / (b + n) if b + n else 0, 2 * ba * na / (ba + na) if ba + na else 0))
        res[x['rep']] = np.array(row)
    return res


if __name__ == '__main__':
    with Pool(8) as P:
        W = dict(P.map(fold, range(8)))
    O = dict(folds={str(f): W[f] for f in W})
    # P2-8 ATRNet
    atr = {}
    for nm, (p, h) in {'chip': ('arms/F.json', None), 'F_sw': ('arms/F_sw.json', None), 'ncm': ('host/host_aug.json', 'ncm')}.items():
        per = [seqHA(f'{RUNS}/EOC_f{f}/{p}', h) for f in range(8)]
        atr[nm] = dict(nreps=[len(x) for x in per], HA_sess=np.mean([np.mean([v[:, 0] for v in x.values()], 0) for x in per], 0).tolist(),
                       avg_fold=[float(np.mean([v[:, 0].mean() for v in x.values()])) for x in per])
        atr[nm]['avg'] = float(np.mean(atr[nm]['avg_fold']))
    atr['contrasts'] = {f'{a}-{b}': nb_ci(np.array(atr[a]['avg_fold']) - np.array(atr[b]['avg_fold'])) for a, b in (('chip', 'ncm'), ('F_sw', 'ncm'), ('chip', 'F_sw'))}
    O['p28_atr'] = atr
    MR = f'{REPO}/runs_v7_addendum_mstar/MSTAR'
    ms = {nm: seqHA(p, h, 7) for nm, (p, h) in {'chip': (f'{MR}/arms/F.json', None), 'ncm': (f'{MR}/host/host_aug.json', 'ncm')}.items()}
    O['p28_mstar'] = {}
    for j, var in ((0, 'tie'), (1, 'argmax')):
        av = {nm: np.array([ms[nm][r][:, j].mean() for r in sorted(ms[nm])]) for nm in ms}
        d = av['chip'] - av['ncm']; n = len(d); se = d.std(ddof=1) / math.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
        O['p28_mstar'][var] = dict(n=n, reps=sorted(ms['chip']), sess={nm: np.mean([ms[nm][r][:, j] for r in sorted(ms[nm])], 0).tolist() for nm in ms},
                                   avg={nm: [float(av[nm].mean()), float(av[nm].std(ddof=1))] for nm in av},
                                   diff=[float(d.mean()), float(d.mean() - tc * se), float(d.mean() + tc * se)])
    json.dump(O, open(f'{D}/vp_rest_result.json', 'w'), indent=1)
    print('done')
