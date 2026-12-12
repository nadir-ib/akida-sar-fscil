"""VERIFIER for P2-7 (independent recomputation; does not import exp/v7_posthoc_gap*.py).
Reads the verifier's own pseudo scores (vp27_pseudo_scores.py), chooses the offset by the addendum rule with its own
vectorised HA(b) evaluation (cross-checked against a direct brute force), applies it to the saved test score matrices,
and recomputes levels, contrasts (Nadeau-Bengio, rho0 = 0.125, df 7), oracle gaps and scale diagnostics.
Run: CUDA_VISIBLE_DEVICES=-1 /usr/bin/python3 vp27_offsets_test.py"""
import os, sys, json, math
import numpy as np
from scipy import stats
from multiprocessing import Pool
REPO = '/home/umut/DEV/Radar-Classification'; RUNS = f'{REPO}/runs_v7'
D = os.path.dirname(os.path.abspath(__file__)); GD = os.path.dirname(D)
NBT = 35; NBP = 30; R = 30
INJECT = os.environ.get('INJECT', '')          # fault injection for R-17: 'sign' | 'basecols' | ''


def point(S, y, b, nb):
    """direct brute force: add b to the new columns, exact tie credit, points."""
    S2 = np.asarray(S, np.float64).copy()
    if INJECT == 'sign': S2[:, nb:] -= b
    elif INJECT == 'basecols': S2[:, :nb] += b
    else: S2[:, nb:] += b
    ism = S2 == S2.max(1, keepdims=True); cr = ism[np.arange(len(y)), y] / ism.sum(1); isb = y < nb
    q = (ism[:, nb:].sum(1) / ism.sum(1)).mean()
    return 100 * cr[isb].mean(), 100 * cr[~isb].mean(), q


def hm(b, n):
    return 2 * b * n / (b + n) if b + n > 0 else 0.0


class Curve:
    """Exact base/new as a function of b for one score matrix, vectorised over many b."""
    def __init__(self, S, y, nb):
        S = np.asarray(S, np.float64); isb = y < nb; i = np.arange(len(y))
        mb, mn = S[:, :nb].max(1), S[:, nb:].max(1); kb = (S[:, :nb] == mb[:, None]).sum(1); kn = (S[:, nb:] == mn[:, None]).sum(1)
        sy = S[i, y]; okb = isb & (sy == mb); okn = ~isb & (sy == mn)
        self.t = mb - mn; self.isb = isb; self.kb, self.kn, self.okb, self.okn = kb, kn, okb, okn
        self.nbr, self.nnr = isb.sum(), (~isb).sum()
    def at(self, B):
        """sorted-cumsum evaluation: base credit from rows with t > b (open) and t == b (shared); new from t < b and t == b."""
        if not hasattr(self, 'ts'):
            o = np.argsort(self.t, kind='stable'); self.ts = self.t[o]
            ob = np.where(self.okb, 1 / self.kb, 0.0)[o]; obt = np.where(self.okb, 1 / (self.kb + self.kn), 0.0)[o]
            on = np.where(self.okn, 1 / self.kn, 0.0)[o]; ont = np.where(self.okn, 1 / (self.kb + self.kn), 0.0)[o]
            self.cob, self.cobt, self.con, self.cont = (np.concatenate([[0.0], np.cumsum(v)]) for v in (ob, obt, on, ont))
        B = np.atleast_1d(np.asarray(B, np.float64))
        lo = np.searchsorted(self.ts, B, 'left'); hi = np.searchsorted(self.ts, B, 'right')   # [lo,hi) rows with t == b
        base = (self.cob[-1] - self.cob[hi]) + (self.cobt[hi] - self.cobt[lo])
        new = self.con[lo] + (self.cont[hi] - self.cont[lo])
        return 100 * base / self.nbr, 100 * new / self.nnr
    def cands(self):
        T = np.unique(self.t); return np.concatenate([[T[0] - 1], T, (T[:-1] + T[1:]) / 2, [T[-1] + 1]])


def eval_mean_ha(curves, B, chunk=400):
    out = np.empty(len(B))
    for s in range(0, len(B), chunk):
        bb = B[s:s + chunk]; h = []
        for c in curves:
            x, n = c.at(bb); h.append(np.where(x + n > 0, 2 * x * n / np.where(x + n > 0, x + n, 1), 0))
        out[s:s + chunk] = np.mean(h, 0)
    return out


def choose(Ss, y):
    curves = [Curve(S, y, NBP) for S in Ss]
    cands = np.unique(np.concatenate([c.cands() for c in curves]))
    mh = eval_mean_ha(curves, cands); best = mh.max()
    tied_exact = cands[mh == best]; tied_tol = cands[mh >= best - 1e-9]
    pick = lambda arr: float(sorted(arr, key=lambda v: (abs(v), v))[0])
    b = pick(tied_exact)
    # full partition of the union thresholds (every interval of the combined piecewise-constant function)
    Tu = np.unique(np.concatenate([c.t for c in curves]))
    full = np.concatenate([[Tu[0] - 1], Tu, (Tu[:-1] + Tu[1:]) / 2, [Tu[-1] + 1]])
    mf = eval_mean_ha(curves, full)
    # brute-force cross-check at the chosen b and 25 random candidates
    rng = np.random.default_rng(0); sel = np.concatenate([[b], rng.choice(cands, min(25, len(cands)), replace=False)])
    dev = 0.0
    for bb in sel:
        hb = np.mean([hm(*point(S, y, bb, NBP)[:2]) for S in Ss]); dev = max(dev, abs(hb - eval_mean_ha(curves, np.array([bb]))[0]))
    per = [point(S, y, b, NBP) for S in Ss]; per0 = [point(S, y, 0.0, NBP) for S in Ss]
    return dict(b=b, b_tol=pick(tied_tol), mean_pseudo_HA=float(best), n_cand=int(len(cands)), n_tied=int(len(tied_exact)),
                tied_range=[float(tied_exact.min()), float(tied_exact.max())], full_partition_max=float(mf.max()),
                full_partition_b=pick(full[mf == mf.max()]), brute_dev=float(dev),
                mean_pseudo_HA_b0=float(np.mean([hm(x[0], x[1]) for x in per0])),
                pseudo_q=float(np.mean([x[2] for x in per])), pseudo_q0=float(np.mean([x[2] for x in per0])),
                pseudo_t_median_newrows=float(np.median(np.concatenate([c.t[~c.isb] for c in curves]))),
                pseudo_t_median_baserows=float(np.median(np.concatenate([c.t[c.isb] for c in curves]))))


def fold(f):
    Z = np.load(f'{D}/pseudo_scores_f{f}.npz'); yq = Z['yq']
    cal = {k: choose(list(Z[k]), yq) for k in ('rule', 'ncm', 'ncm_cont')}
    y = np.load(f'{RUNS}/EOC_f{f}/feat/f_clite.npz')['yte']
    src = {'chip': (np.load(f'{RUNS}/EOC_f{f}/arms/F_scores.npz'), '', 'rule'),
           'F_sw': (np.load(f'{RUNS}/EOC_f{f}/arms/F_sw_scores.npz'), '', 'rule'),
           'ncm': (np.load(f'{RUNS}/EOC_f{f}/host/host_aug_scores.npz'), 'ncm__', 'ncm'),
           'ncm_cont': (np.load(f'{RUNS}/EOC_f{f}/host/host_aug_scores.npz'), 'ncm_cont__', 'ncm_cont')}
    lev = {}
    for nm, (z, pre, cl) in src.items():
        b = cal[cl]['b']; rows = []
        for r in range(R):
            S = np.asarray(z[f'{pre}r{r}_K5_acq'], np.float64); assert S.shape == (16000, 40) and np.isfinite(S).all()
            bb, nn, q = point(S, y, b, NBT); b0, n0, q0 = point(S, y, 0.0, NBT)
            c = Curve(S, y, NBT); cc = c.cands(); x, n = c.at(cc); h = np.where(x + n > 0, 2 * x * n / np.where(x + n > 0, x + n, 1), 0)
            ob = cc[h == h.max()]; ob = float(sorted(ob, key=lambda v: (abs(v), v))[0])
            rows.append(dict(base=bb, new=nn, HA=hm(bb, nn), base0=b0, new0=n0, HA0=hm(b0, n0), maxHA=float(h.max()),
                             q=q, q0=q0, oracle_b=ob, t_med_new=float(np.median(c.t[~c.isb])), t_med_base=float(np.median(c.t[c.isb]))))
        lev[nm] = {k: float(np.mean([r_[k] for r_ in rows])) for k in rows[0]}
        lev[nm]['n_reps'] = len(rows)
    return f, cal, lev


def nb_ci(d, rho0=0.125):
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) * math.sqrt(1 / n + rho0 / (1 - rho0)); tc = stats.t.ppf(0.975, n - 1)
    return dict(mean=float(d.mean()), lo=float(d.mean() - tc * se), hi=float(d.mean() + tc * se), neg=int((d < 0).sum()), pos=int((d > 0).sum()))


if __name__ == '__main__':
    with Pool(8) as P:
        out = P.map(fold, range(8))
    CAL = {f: c for f, c, _ in out}; LEV = {f: l for f, _, l in out}
    res = dict(inject=INJECT, calib={str(f): CAL[f] for f in CAL}, levels={str(f): LEV[f] for f in LEV})
    L = ['chip', 'F_sw', 'ncm', 'ncm_cont']
    res['level_means'] = {nm: {k: float(np.mean([LEV[f][nm][k] for f in range(8)])) for k in LEV[0][nm]} for nm in L}
    res['contrasts'] = {}
    for a, b in (('chip', 'ncm'), ('F_sw', 'ncm'), ('chip', 'ncm_cont'), ('F_sw', 'ncm_cont'), ('chip', 'F_sw')):
        res['contrasts'][f'{a}-{b}'] = {k: nb_ci([LEV[f][a][k] - LEV[f][b][k] for f in range(8)])
                                        for k in ('new', 'HA', 'base', 'new0', 'HA0', 'base0', 'maxHA')}
    json.dump(res, open(f'{D}/vp27_result{("_inject_" + INJECT) if INJECT else ""}.json', 'w'), indent=1)
    print(json.dumps(res['contrasts']['chip-ncm'], indent=0))
