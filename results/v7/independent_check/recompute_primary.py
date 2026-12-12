"""Independent recomputation of the V7 primary analysis (FROZEN_PROTOCOL_V7 §7 D-17, §8 A1/A2/D-CI/D-REG).
Written from the protocol text only; does NOT import v7_aggregate or any exp/ module. Read-only on runs_v7/.
"""
import json, sys, numpy as np
from scipy import stats

ROOT = '/home/umut/DEV/Radar-Classification'
NF, R, K, C, RHO0, NBASE, T_S5A = 8, 30, 5, 2.5, 0.125, 35, 7.5
out = {}

def tie_credit(S, y):
    """exact tie-random credit mean(ismax[y]/sum(ismax)) over all 40 (seen = all 40 at the final step session)."""
    S = S.astype(np.float64)
    m = S.max(1, keepdims=True)
    ism = (S == m)
    return ism[np.arange(len(y)), y] / ism.sum(1)

chip_new, host_new, chip_HA, host_HA = [], [], [], []
n_inspected = 0; tie_stats = []
for f in range(NF):
    feat = np.load(f'{ROOT}/runs_v7/EOC_f{f}/feat/f_clite.npz')
    y = feat['yte'].astype(int)
    y2 = np.load(f'{ROOT}/runs_v7/EOC_f{f}/arrays.npz')['yte'].astype(int)
    assert (y == y2).all() and np.bincount(y, minlength=40).tolist() == [400]*40
    new = y >= NBASE
    assert new.sum() == 2000
    zc = np.load(f'{ROOT}/runs_v7/EOC_f{f}/arms/F_scores.npz')
    zh = np.load(f'{ROOT}/runs_v7/EOC_f{f}/host/host_aug_scores.npz')
    cn, hn, ch, hh = [], [], [], []
    for r in range(R):
        Sc = zc[f'r{r}_K{K}_acq']; Sh = zh[f'ncm__r{r}_K{K}_acq']
        assert Sc.shape == (16000, 40) and Sh.shape == (16000, 40)
        # chip scores must be exact integers (D-19 / A14)
        assert np.all(Sc.astype(np.float64) == np.round(Sc.astype(np.float64)))
        n_inspected += 2
        for S, accN, accH in ((Sc, cn, ch), (Sh, hn, hh)):
            cr = tie_credit(S, y)
            b, nw = 100*cr[~new].mean(), 100*cr[new].mean()
            accN.append(nw); accH.append(2*b*nw/(b+nw) if b+nw > 0 else 0.0)
        tie_stats.append((f, r, float(((Sc == Sc.max(1, keepdims=True)).sum(1) > 1).mean()),
                          float(((Sh == Sh.max(1, keepdims=True)).sum(1) > 1).mean())))
    chip_new.append(np.mean(cn)); host_new.append(np.mean(hn))
    chip_HA.append(np.mean(ch)); host_HA.append(np.mean(hh))
    print(f'fold {f}: chip_new {chip_new[-1]:.6f} host_new {host_new[-1]:.6f} chip_HA {chip_HA[-1]:.6f} host_HA {host_HA[-1]:.6f}', flush=True)
print('score matrices inspected:', n_inspected)
ts = np.array([t[2:] for t in tie_stats])
print('fraction of rows with a tied max: chip min/max', ts[:, 0].min(), ts[:, 0].max(), ' host min/max', ts[:, 1].min(), ts[:, 1].max())

chip_new, host_new, chip_HA, host_HA = map(np.array, (chip_new, host_new, chip_HA, host_HA))
n = NF; tq = stats.t.ppf(0.975, n-1); infl = np.sqrt(1/n + RHO0/(1-RHO0))

def fieller(a, b):
    """a = chip-c, b = host-c per fold. Solve (mean d)^2 = t^2 * infl^2 * var(d), d = a - r b."""
    ma, mb = a.mean(), b.mean()
    saa, sbb, sab = np.var(a, ddof=1), np.var(b, ddof=1), np.cov(a, b, ddof=1)[0, 1]
    q = (tq*infl)**2
    A = mb**2 - q*sbb; B = -2*(ma*mb - q*sab); Cc = ma**2 - q*saa
    disc = B*B - 4*A*Cc
    est = ma/mb
    if A > 0 and disc > 0:
        r1, r2 = sorted([(-B - np.sqrt(disc))/(2*A), (-B + np.sqrt(disc))/(2*A)]); kind = 'bounded'
    elif A < 0 and disc > 0:
        r1, r2 = sorted([(-B - np.sqrt(disc))/(2*A), (-B + np.sqrt(disc))/(2*A)]); kind = 'two-ray'
    else:
        r1 = r2 = np.nan; kind = 'unbounded'
    # grid root search: |T(r)| - t
    def g(r):
        d = a - r*b
        return abs(d.mean())/(d.std(ddof=1)*infl) - tq
    grid = np.linspace(-2, 4, 600001)
    gv = np.array([g(r) for r in grid[::100]])  # coarse
    roots = []
    gg = grid[::100]
    for i in np.where(np.sign(gv[:-1]) != np.sign(gv[1:]))[0]:
        lo, hi = gg[i], gg[i+1]
        for _ in range(100):
            mid = (lo+hi)/2
            if np.sign(g(mid)) == np.sign(g(lo)): lo = mid
            else: hi = mid
        roots.append((lo+hi)/2)
    return dict(est=est, LB=r1, UB=r2, kind=kind, A=A, grid_roots=roots, half_width=(r2-r1)/2)

fn = fieller(chip_new - C, host_new - C)
fh = fieller(chip_HA - C, host_HA - C)
print('theta_new', fn); print('theta_HA', fh)

# S5(a): one-sided 97.5% LB of mean(host_new - c), corrected SE, t_{0.975,7}
h = host_new - C
lb = h.mean() - tq*h.std(ddof=1)*infl
print(f'S5(a) LB = {lb:.6f} (threshold {T_S5A}) holds={lb > T_S5A}; mean={h.mean():.6f} sd={h.std(ddof=1):.6f} t={tq:.6f} infl={infl:.6f}')

# S5(b): K5 - K1 host NCM(aug) new-class. K1 scores are not saved (A16 saves K5/K10 only) ->
# K1 taken from per-repeat host_aug.json records (field new.exp); K5 from JSON cross-checked against our score recompute.
k1, k5j = [], []
for f in range(NF):
    d = json.load(open(f'{ROOT}/runs_v7/EOC_f{f}/host/host_aug.json'))
    def fold_mean(Kq):
        v = [run['sessions'][-1]['test30']['ncm']['new']['exp'] for run in d['runs']
             if run['K'] == Kq and run['mode'] == 'step' and run['shot_mode'] == 'acq']
        assert len(v) == R, (f, Kq, len(v))
        return 100*np.mean(v)
    k1.append(fold_mean(1)); k5j.append(fold_mean(5))
k1, k5j = np.array(k1), np.array(k5j)
print('max |K5 json - K5 recomputed from scores| =', np.abs(k5j - host_new).max())
dd = host_new - k1
T = dd.mean()/(dd.std(ddof=1)*infl); p = stats.t.sf(T, n-1)
print(f'S5(b): mean K5-K1 = {dd.mean():.6f}, T = {T:.4f}, one-sided p = {p:.3e}, holds={p < 0.025}')
print('K1 per fold', k1)

out = dict(chip_new_fold=chip_new.tolist(), host_new_fold=host_new.tolist(), chip_HA_fold=chip_HA.tolist(),
           host_HA_fold=host_HA.tolist(), theta_new={k: (v if not isinstance(v, np.floating) else float(v)) for k, v in fn.items()},
           theta_HA={k: (v if not isinstance(v, np.floating) else float(v)) for k, v in fh.items()},
           S5a_LB=float(lb), S5b=dict(mean=float(dd.mean()), T=float(T), p=float(p)), host_K1_fold=k1.tolist(),
           t=float(tq), infl=float(infl), n_score_matrices=n_inspected)
json.dump(out, open(f'{ROOT}/docs/paper/evidence/v7/independent_check/recompute_out.json', 'w'), indent=1, default=float)
