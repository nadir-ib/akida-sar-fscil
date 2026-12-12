"""V8-C post-run verifier: independent recomputation of H6, H1, H3 (Holm family) and descriptive values from the saved
per-backbone score matrices. Imports NO project code (not v8c_analysis, v7_posthoc, v7_aggregate, v7_common).
Definitions from ADDENDUM_V8C.md §4, §7: equal type weight within base (ids 0-34) and new (35-39) groups; exact frontier of
an offset beta added to the new-class columns, with tie credit 1/|argmax set|; AUSUC = trapezoid over all frontier
vertices (x100); reading at a base level: upper envelope at an exact level, linear interpolation between adjacent path
vertices otherwise, NaN outside; repeat -> backbone mean (nanmean over 30) -> fold mean of 2 backbones; Nadeau-Bengio
corrected t, rho0 = 0.125, df = n - 1; Holm one-sided alpha 0.025 over {H6, H1, H3}.
Run: python -I recompute.py <repo_root> <out_json> [--selftest]"""
import sys, os, json, math
import numpy as np
from scipy import stats
NB = 35; RHO0 = 0.125; CH = 2.5

# ---------------------------------------------------------------- readouts
def default_point(S, y, w):
    mx = S.max(1); ism = S == mx[:, None]; cr = ism[np.arange(len(y)), y] / ism.sum(1)
    b = y < NB
    return 100 * (cr[b] * w[b]).sum() / w[b].sum(), 100 * (cr[~b] * w[~b]).sum() / w[~b].sum()

def frontier(S, y, w):
    """Vertices (in increasing beta) of base%/new% when beta is added to columns >= NB. Own implementation via sorting."""
    S = np.asarray(S, np.float64); n = len(y); b = y < NB
    mb = S[:, :NB].max(1); mn = S[:, NB:].max(1)
    kb = (S[:, :NB] == mb[:, None]).sum(1); kn = (S[:, NB:] == mn[:, None]).sum(1)
    sy = S[np.arange(n), y]
    t = mb - mn                                   # base group wins iff beta < t; tie iff beta == t
    cb = np.where(b & (sy == mb), w, 0.0); cn = np.where(~b & (sy == mn), w, 0.0)
    o = np.argsort(t, kind='stable'); ts = t[o]
    U = np.unique(ts)
    # per-unique-threshold sums
    lo = np.searchsorted(ts, U, 'left'); hi = np.searchsorted(ts, U, 'right')
    def seg(v):
        c = np.concatenate([[0.0], np.cumsum(v[o])]); return c, c[hi] - c[lo]
    cB_open, gB_open = seg(cb / kb); _, gB_tie = seg(cb / (kb + kn))
    cN_open, gN_open = seg(cn / kn); _, gN_tie = seg(cn / (kb + kn))
    totB = cB_open[-1]
    # beta = U_j: base open credit from rows with t > U_j, plus tie credit of rows t == U_j; new: rows t < U_j open + tie
    B_at = (totB - cB_open[hi]) + gB_tie; N_at = cN_open[lo] + gN_tie
    # beta in (U_j, U_j+1): base rows t > U_j, new rows t <= U_j
    B_aft = totB - cB_open[hi]; N_aft = cN_open[hi]
    m = len(U); B = np.empty(2 * m + 1); N = np.empty(2 * m + 1)
    B[0] = totB; N[0] = 0.0; B[1::2] = B_at; N[1::2] = N_at; B[2::2] = B_aft; N[2::2] = N_aft
    return 100 * B / w[b].sum(), 100 * N / w[~b].sum()

def ausuc(B, N):
    return 100 * float(np.sum(-np.diff(B / 100) * (N[1:] + N[:-1]) / 200))

def read_at(B, N, x, tol=1e-9):
    """Path is base non-increasing, new non-decreasing along beta."""
    if not (B.min() - tol <= x <= B.max() + tol): return math.nan
    ex = np.abs(B - x) <= tol
    if ex.any(): return float(N[ex].max())
    k = np.where(B > x)[0].max()                  # last vertex above x; k+1 is below x
    x0, y0, x1, y1 = B[k], N[k], B[k + 1], N[k + 1]
    return float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))

def within_new(S, y, w):
    m = y >= NB; Sn = S[m][:, NB:]; yy = y[m] - NB
    ism = Sn == Sn.max(1)[:, None]; cr = ism[np.arange(len(yy)), yy] / ism.sum(1)
    return 100 * (cr * w[m]).sum() / w[m].sum()

def grid81(Sc, Sh, y, w):
    def curve(S):
        f = S[np.isfinite(S)]; sp = float(f.max() - f.min())
        bs, ns = [], []
        for be in np.linspace(-sp, sp, 81):
            S2 = S.astype(np.float32).copy(); S2[:, NB:] += np.float32(be)
            bb, nn = default_point(S2.astype(np.float64), y, w); bs.append(bb); ns.append(nn)
        return np.array(bs), np.array(ns)
    bc, nc = curve(Sc); bh, nh = curve(Sh)
    tgt = bc[40]; o = np.argsort(bh, kind='stable')
    if not (bh.min() - 1e-12 <= tgt <= bh.max() + 1e-12): return math.nan
    return nc[40] - float(np.interp(tgt, bh[o], nh[o]))

def hm(b, n): return 2 * b * n / (b + n) if b + n > 0 else 0.0

# ---------------------------------------------------------------- statistics
def cf(n, rho=RHO0): return 1.0 / n + rho / (1 - rho)
def ctest(d, rho=RHO0, level=0.95):
    d = np.asarray(d, float); d = d[np.isfinite(d)]; n = len(d); se = d.std(ddof=1) * math.sqrt(cf(n, rho))
    t = d.mean() / se; q = stats.t.ppf(0.5 + level / 2, n - 1)
    return dict(n=n, mean=float(d.mean()), lo=float(d.mean() - q * se), hi=float(d.mean() + q * se),
                p_less=float(stats.t.cdf(t, n - 1)), n_neg=int((d < 0).sum()))
def tost(d, delta):
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) * math.sqrt(cf(n))
    p1 = stats.t.sf((d.mean() + delta) / se, n - 1); p2 = stats.t.cdf((d.mean() - delta) / se, n - 1)
    c90 = ctest(d, level=0.90); c95 = ctest(d)
    return dict(mean=float(d.mean()), ci90=[c90['lo'], c90['hi']], ci95=[c95['lo'], c95['hi']], p_tost=float(max(p1, p2)))
def holm(p, alpha):
    order = sorted(p, key=lambda k: p[k]); m = len(order); rej = {}; go = True
    for i, k in enumerate(order):
        go = go and p[k] <= alpha / (m - i); rej[k] = go
    return rej
def fieller_numeric(a, b, level=0.95):
    """Set {r: |mean(a - r b)| <= q * sd(a - r b) * sqrt(cf)}; numeric root finding (independent of closed form)."""
    from scipy.optimize import brentq
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a); q = stats.t.ppf(0.5 + level / 2, n - 1)
    g = lambda r: abs((a - r * b).mean()) - q * (a - r * b).std(ddof=1) * math.sqrt(cf(n))
    est = a.mean() / b.mean(); assert g(est) < 0
    grid = np.linspace(est - 50, est + 50, 200001); gv = np.array([g(r) for r in grid[::100]])
    lo_r = hi_r = None
    xs = grid[::100]
    inside = gv <= 0
    if inside[0] or inside[-1]: return dict(kind='not bounded on +-50', est=est)
    i0 = np.where(inside)[0]
    lo_r = brentq(g, xs[i0[0] - 1], xs[i0[0]]); hi_r = brentq(g, xs[i0[-1]], xs[i0[-1] + 1])
    return dict(kind='bounded', LB=lo_r, UB=hi_r, est=est)
def region(tn, th, gate, r0=0.80):
    if not gate: return 'NL'
    if tn['kind'] != 'bounded': return 'E'
    ha_ok = th['kind'] == 'bounded' and th['LB'] > r0
    if tn['UB'] < r0: return 'C'
    if tn['UB'] < 1: return 'B' if (tn['LB'] > r0 and ha_ok) else 'D'
    if tn['LB'] > 1 and ha_ok: return 'S'
    if r0 < tn['LB'] <= 1 and ha_ok: return 'A'
    return 'E'

# ---------------------------------------------------------------- per backbone
CHAIN = [('cont_ncm', 'host', 'ncm_cont'), ('ncm', 'host', 'ncm'), ('binproto', 'host', 'binproto'),
         ('multiproto10', 'host', 'multiproto10'), ('F1_sw', 'arm', 'F1_sw'), ('F_sw', 'arm', 'F_sw'), ('F', 'arm', 'F')]
EXTRA = [('F_sep_sw', 'arm', 'F_sep_sw'), ('binproto_sameW', 'arm', 'binproto_sameW')]

def backbone(bd, R=30):
    y = np.load(f'{bd}/feat/f_clite.npz')['yte'].astype(np.int64)
    cnt = np.bincount(y, minlength=40); wt = 1.0 / cnt[y]; w1 = np.ones(len(y))
    H = np.load(f'{bd}/host/host_aug_scores.npz'); A = {nm: np.load(f'{bd}/arms/{nm}_scores.npz') for nm in ('F', 'F_sw', 'F1_sw', 'F_sep_sw', 'binproto_sameW')}
    get = lambda src, nm, r, K: (H[f'{nm}__r{r}_K{K}_acq'] if src == 'host' else A[nm][f'r{r}_K{K}_acq']).astype(np.float64)
    out = {}; nmat = 0
    def put(k, v): out.setdefault(k, []).append(v)
    for r in range(R):
        for tag, w in (('', wt), ('_img', w1)):
            fr, au, d0 = {}, {}, {}
            for key, src, nm in CHAIN + EXTRA:
                S = get(src, nm, r, 5); nmat += 1
                assert S.shape == (len(y), 40) and np.isfinite(S).all()
                B, N = frontier(S, y, w); fr[key] = (B, N); au[key] = ausuc(B, N); d0[key] = default_point(S, y, w)
            tgt = min(d0[k][0] for k, _, _ in CHAIN)
            at = lambda k, x: read_at(fr[k][0], fr[k][1], x)
            put('H6' + tag, d0['F'][1] - at('ncm', d0['F'][0])); put('H1' + tag, au['F'] - au['ncm'])
            put('H3' + tag, at('F_sw', tgt) - at('binproto', tgt))
            if tag: continue
            put('tgt', tgt); put('H2', au['ncm'] - au['cont_ncm']); put('H4', au['F'] - au['F_sw'])
            put('chip_ncm_common', at('F', tgt) - at('ncm', tgt)); put('Fsw_ncm_common', at('F_sw', tgt) - at('ncm', tgt))
            put('proto_ncm_common', at('binproto', tgt) - at('ncm', tgt))
            put('H7', au['F_sep_sw'] - au['binproto_sameW']); put('Fsep_ncm', au['F_sep_sw'] - au['ncm']); put('Fsep_Fsw', au['F_sep_sw'] - au['F_sw'])
            put('ausuc_F', au['F']); put('ausuc_ncm', au['ncm'])
            put('wn', within_new(get('arm', 'F', r, 5), y, wt) - within_new(get('host', 'ncm', r, 5), y, wt))
            put('grid81', grid81(get('arm', 'F', r, 5), get('host', 'ncm', r, 5), y, wt))
            # sanity: default point lies on own frontier (beta = 0) for chip F
            put('_F_default_minus_frontier', d0['F'][1] - at('F', d0['F'][0]))
        bn, nn = default_point(get('host', 'ncm', r, 10), y, wt); bc, nc = default_point(get('arm', 'F', r, 10), y, wt)
        put('K10_ncm_new', nn); put('K10_chip_new', nc); put('K10_ncm_ha', hm(bn, nn)); put('K10_chip_ha', hm(bc, nc))
    res = {k: dict(mean=float(np.nanmean(v)), nan=int(np.isnan(v).sum()), n=len(v)) for k, v in out.items()}
    res['_n_matrices'] = nmat
    return res

def selftest():
    rng = np.random.default_rng(1)
    for trial in range(30):
        n = 300; y = rng.integers(0, 40, n); S = rng.integers(0, 6, (n, 40)).astype(float)    # tie-rich integer scores
        cnt = np.bincount(y, minlength=40); cnt[cnt == 0] = 1; w = 1.0 / cnt[y]
        if (y < NB).sum() == 0 or (y >= NB).sum() == 0: continue
        B, N = frontier(S, y, w)
        # brute force: every vertex equals the default point after the offset
        mb = S[:, :NB].max(1); mn = S[:, NB:].max(1); U = np.unique(mb - mn)
        betas = np.concatenate([[U[0] - 1], np.ravel(np.column_stack([U, np.concatenate([(U[:-1] + U[1:]) / 2, [U[-1] + 1]])]))])
        for i, be in enumerate(betas):
            S2 = S.copy(); S2[:, NB:] += be; bb, nn = default_point(S2, y, w)
            assert abs(bb - B[i]) < 1e-9 and abs(nn - N[i]) < 1e-9, (trial, i)
    # AUSUC known answers: perfect separable scores -> 100 (area of unit square); constant scores -> tie diagonal
    y = np.array([0] * 35 + list(range(35, 40))); y = np.concatenate([np.arange(40)] * 3)
    S = np.zeros((len(y), 40)); S[np.arange(len(y)), y] = 1.0; w = np.ones(len(y))
    B, N = frontier(S, y, w); a1 = ausuc(B, N)
    S0 = np.zeros((len(y), 40)); B0, N0 = frontier(S0, y, w); a0 = ausuc(B0, N0)
    assert abs(a1 - 100) < 1e-9, a1
    print(f'selftest: frontier == brute-force offset on 30 tie-rich weighted matrices; AUSUC perfect={a1:.4f} all-tied={a0:.4f}')
    # stats known answers
    d = np.array([-1.0, -2, -3, -1, -2, -3, -1, -2]); c = ctest(d)
    se = d.std(ddof=1) * math.sqrt(1 / 8 + 0.125 / 0.875); assert abs(c['p_less'] - stats.t.cdf(d.mean() / se, 7)) < 1e-15
    assert holm({'a': 0.001, 'b': 0.02, 'c': 0.024}, 0.025) == {'a': True, 'b': False, 'c': False}
    assert holm({'a': 0.001, 'b': 0.012, 'c': 0.024}, 0.025) == {'a': True, 'b': True, 'c': True}
    print('selftest: corrected t and Holm known answers OK')

if __name__ == '__main__':
    root, outp = sys.argv[1], sys.argv[2]
    selftest()
    if '--selftest' in sys.argv: sys.exit(0)
    bbres = {}
    for f in range(8):
        for k in (0, 1):
            nm = f'EOC_f{f}_s{k}'; bbres[nm] = backbone(f'{root}/runs_v8c/{nm}'); print(nm, 'matrices', bbres[nm]['_n_matrices'], flush=True)
    keys = [k for k in bbres['EOC_f0_s0'] if not k.startswith('_n')]
    fold = {k: np.array([np.nanmean([bbres[f'EOC_f{f}_s{s}'][k]['mean'] for s in (0, 1)]) for f in range(8)]) for k in keys}
    fam = {h: ctest(fold[h]) for h in ('H6', 'H1', 'H3')}
    rej = holm({h: fam[h]['p_less'] for h in fam}, 0.025)
    for h in fam: fam[h]['holm_rejected'] = rej[h]; fam[h]['per_fold'] = fold[h].tolist()
    desc = {k: ctest(fold[k]) for k in ('chip_ncm_common', 'Fsw_ncm_common', 'proto_ncm_common', 'wn', 'grid81', 'H6_img', 'H1_img', 'H3_img', 'H7', 'Fsep_ncm', 'Fsep_Fsw')}
    desc['H2'] = tost(fold['H2'], 0.5); desc['H4'] = tost(fold['H4'], 0.3)
    rho = {str(r): {h: ctest(fold[h], rho=r)['p_less'] for h in ('H6', 'H1', 'H3')} for r in (0.0, 0.05, 0.10, 0.125, 0.20, 0.30)}
    a10 = fold['K10_chip_new'] - CH; b10 = fold['K10_ncm_new'] - CH
    gateLB = float(b10.mean() - stats.t.ppf(0.975, 7) * b10.std(ddof=1) * math.sqrt(cf(8)))
    tn = fieller_numeric(a10, b10); th = fieller_numeric(fold['K10_chip_ha'] - CH, fold['K10_ncm_ha'] - CH)
    h5 = dict(gate_LB=gateLB, gate_holds=gateLB > 7.5, theta_new=tn, theta_HA=th, region=region(tn, th, gateLB > 7.5))
    out = dict(family=fam, descriptive=desc, rho_grid=rho, H5=h5, common_target_mean=float(fold['tgt'].mean()),
               ausuc_levels=dict(F=float(fold['ausuc_F'].mean()), ncm=float(fold['ausuc_ncm'].mean())),
               max_abs_F_default_minus_own_frontier=float(np.nanmax(np.abs(fold['_F_default_minus_frontier']))),
               per_backbone=bbres, n_backbones=len(bbres), n_matrices=sum(v['_n_matrices'] for v in bbres.values()))
    json.dump(out, open(outp, 'w'), indent=1, default=float)
    for h in fam: print(h, {k: fam[h][k] for k in ('mean', 'lo', 'hi', 'p_less', 'n_neg', 'holm_rejected')})
    print('H5', h5)
