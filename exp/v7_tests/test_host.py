"""Unit tests for exp/host_baselines_v7.py (c1 PLAN §4.8: U17, U18, U19, U2(ii), resume, timing at real size) plus
exactness checks of the fast implementations (FeCAM push-through, RanPAC dual, SLDA streaming, TEEN, CL2N).
Synthetic data only; accuracies are computed for internal asserts and never printed.
Run: python exp/v7_tests/test_host.py [name-prefix ...]   (e.g. 'T-time' runs only the real-size timing test)"""
import os, sys, json, time, signal, subprocess, tempfile, shutil, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP); sys.path.insert(0, HERE)
import numpy as np
import v7_common as vc
import host_baselines_v7 as hb
from harness import test, run_all, PY

C = vc.C
NB, NN, NC = 35, 5, 40
TMP = os.environ.get('TMPDIR', f'{vc.RUNS}/tmp')
SCRIPT = f'{EXP}/host_baselines_v7.py'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', TMPDIR=TMP)
EVID = f'{vc.REPO}/docs/paper/evidence/v7_g1_host'


def make_feat(d, n_tr=40, n_va=10, n_pool=60, n_te=25, n_te45=25, D=512, sep=False, seed=20270, gen=1, occ_add=0.03,
              cont=True, Dc=None, cont_neg=True, fold=0):
    """Synthetic f_clite.npz (+ .json) and c_cont.npz in the V7_SCHEMA layout. sep=True: disjoint bit blocks per class
    (separable); else 8 shared super-prototypes (hard)."""
    os.makedirs(d, exist_ok=True); r = np.random.default_rng(gen); Dc = Dc or D
    if sep:
        blk = D // NC; proto = np.zeros((NC, D), np.uint8)
        for c in range(NC):
            proto[c, c * blk:(c + 1) * blk] = 1
        drop, add = 0.2, 0.005
    else:
        sup = (r.random((8, D)) < 0.2).astype(np.uint8); proto = np.empty((NC, D), np.uint8)
        for c in range(NC):
            m_ = r.random(D) < 0.3; proto[c] = np.where(m_, (r.random(D) < 0.2).astype(np.uint8), sup[c % 8])
        drop, add = 0.35, occ_add

    def noisy(c, n):
        Z = np.repeat(proto[c][None], n, 0)
        Z = np.where(r.random(Z.shape) < drop, 0, Z); Z = np.where(r.random(Z.shape) < add, 1, Z)
        return Z.astype(np.uint8)
    grid = np.arange(0, 360, 5)
    Ftr = np.concatenate([noisy(c, n_tr) for c in range(NB)]); ytr = np.repeat(np.arange(NB), n_tr).astype(np.int32)
    Fva = np.concatenate([noisy(c, n_va) for c in range(NB)]); yva = np.repeat(np.arange(NB), n_va).astype(np.int32)
    Fnp = np.concatenate([noisy(NB + c, n_pool) for c in range(NN)]); ynp = np.repeat(np.arange(NN), n_pool).astype(np.int32)
    Fnp_aug = np.stack([np.where(r.random(Fnp.shape) < 0.03, 1 - Fnp, Fnp) for _ in range(4)], 1).astype(np.uint8)
    Fte = np.concatenate([noisy(c, n_te) for c in range(NC)]); yte = np.repeat(np.arange(NC), n_te).astype(np.int32)
    Fte45 = np.concatenate([noisy(c, n_te45) for c in range(NC)]); yte45 = np.repeat(np.arange(NC), n_te45).astype(np.int32)
    arr = dict(Ftr=Ftr, ytr=ytr, tr_az=r.choice(grid, len(Ftr)).astype(np.int32), Fva=Fva, yva=yva,
               va_az=r.choice(grid, len(Fva)).astype(np.int32), Fnp=Fnp, ynp=ynp,
               pool_az=r.choice(grid, len(Fnp)).astype(np.int32), Fnp_aug=Fnp_aug, Fte=Fte, yte=yte, Fte45=Fte45, yte45=yte45)
    path = f'{d}/f_clite.npz'; vc.atomic_npz(path, **arr)
    meta = dict(synthetic=True, fold=fold, seed=seed, n_base=NB, n_new=NN, dim=D, ceil=None, W_vendor=vc.vendor_w(Ftr),
                base_types=[f'B{i}' for i in range(NB)], new_types=[f'N{i}' for i in range(NN)], passes=None,
                sha={k: vc.sha_array(v) for k, v in arr.items()})
    vc.atomic_json(path[:-4] + '.json', meta)
    if cont:
        mu = r.normal(0, 1, (NC, Dc)) * (3.0 if sep else 1.0)
        lo = None if cont_neg else 0.0
        cf = lambda c, n: np.clip(mu[c] + r.normal(0, 1, (n, Dc)), lo, None).astype(np.float16)
        Ctr = np.concatenate([cf(c, n_tr) for c in range(NB)]); Cva = np.concatenate([cf(c, n_va) for c in range(NB)])
        Cnp = np.concatenate([cf(NB + c, n_pool) for c in range(NN)])
        Cnp_aug = np.stack([(Cnp + r.normal(0, 0.1, Cnp.shape)).clip(lo, None).astype(np.float16) for _ in range(4)], 1)
        Cte = np.concatenate([cf(c, n_te) for c in range(NC)]); Cte45 = np.concatenate([cf(c, n_te45) for c in range(NC)])
        vc.atomic_npz(f'{d}/c_cont.npz', Ctr=Ctr, Cva=Cva, Cnp=Cnp, Cnp_aug=Cnp_aug, Cte=Cte, Cte45=Cte45)
    return path


def default_tuning(meta, cont_tukey=None):
    d = {'teen': [0.5, 16.0], 'slda': 1e-4, 'fecam': 100.0, 'ridge': 1.0, 'logreg': 0.1, 'fecam_cont': 100.0}
    return dict(chosen=dict(d), defaults=dict(d), heads={'fecam_cont': {'tukey': cont_tukey}})


def load(path):
    Z = dict(np.load(path)); meta = json.load(open(path[:-4] + '.json')); return Z, meta


def ctxs(Z, meta, Zc=None):
    q = {'test30': Z['Fte'], 'test45': Z['Fte45']}
    cb = hb.Ctx(Z['Ftr'], Z['ytr'], range(NB), NC, q, True, meta['seed'])
    cc = hb.Ctx(Zc['Ctr'], Z['ytr'], range(NB), NC, {'test30': Zc['Cte'], 'test45': Zc['Cte45']}, False,
                meta['seed']) if Zc is not None else None
    return cb, cc


def run(args, check=True):
    p = subprocess.run([PY, SCRIPT] + args, env=ENV, capture_output=True, text=True, cwd=vc.REPO)
    if check and p.returncode != 0:
        raise AssertionError(f'rc {p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}')
    return p


def tmpdir(name):
    d = tempfile.mkdtemp(prefix=f'host_{name}_', dir=TMP); return d


# ------------------------------------------------------------------ exactness of fast implementations
@test('X1 FeCAM push-through distance equals the dense Eq. 7-10 computation (binary, continuous, Tukey on/off, K1)')
def x1():
    r = np.random.default_rng(3)
    for n, D, lam, gamma, binary in [(5, 64, 0.5, 100.0, True), (25, 64, 0.5, 1.0, True), (160, 96, 0.5, 10.0, True),
                                     (5, 64, None, 100.0, False), (40, 64, 0.5, 1000.0, False), (1, 64, 0.5, 100.0, True)]:
        X = (r.random((n, D)) < 0.2).astype(np.float64) if binary else np.abs(r.normal(0, 1, (n, D))) if lam else r.normal(0, 1, (n, D))
        X[:, 0] = 1 if binary else X[:, 0]                    # a class-constant bit
        Q = (r.random((50, D)) < 0.2).astype(np.float64) if binary else np.abs(r.normal(0, 1, (50, D)))
        m = hb.FeCAMClass(X, gamma, lam); d = m.dist(Q)
        mu_t = hb.tukey(X.mean(0), lam); Y = hb.tukey(Q, lam) - mu_t
        if n < 2:
            ref = (Y * Y).sum(1)
        else:
            S = np.cov(hb.tukey(X, lam), rowvar=False); V1 = np.diag(S).mean(); V2 = (S.sum() - np.trace(S)) / (D * (D - 1))
            Ss = S + gamma * V1 * np.eye(D) + gamma * V2 * (1 - np.eye(D))
            sd = np.sqrt(np.diag(Ss)); Sh = Ss / np.outer(sd, sd)
            ref = np.einsum('ij,jk,ik->i', Y, np.linalg.inv(Sh), Y)
        assert np.all(np.isfinite(d)) and np.allclose(d, ref, rtol=1e-8, atol=1e-8), (n, D, lam, np.abs(d - ref).max())


@test('X2 RanPAC dual (block Schur) equals the primal (G + lam I)^-1 C of the paper, all sessions')
def x2():
    r = np.random.default_rng(4); D = 32; M = 300
    Xb = (r.random((NB * 6, D)) < 0.3).astype(np.float64); yb = np.repeat(np.arange(NB), 6)
    Q = (r.random((40, D)) < 0.3).astype(np.float64)
    ctx = hb.Ctx(Xb, yb, range(NB), NC, {'q': Q}, False, 7)
    h = hb.RanPAC(ctx, M, [10.0 ** e for e in range(-8, 9)], 0.8)
    new = {35: (r.random((3, D)) < 0.3).astype(np.float64), 37: (r.random((4, D)) < 0.3).astype(np.float64)}
    for seen, nw in [(list(range(NB)), {}), (list(range(NB)) + [37], {37: new[37]}), (list(range(NB)) + [37, 35], new)]:
        S = h.scores(hb.Sess(seen, nw, {}))['q'][:, seen]
        X = np.concatenate([Xb] + [nw[c] for c in seen if c in nw]); y = np.concatenate([yb] + [np.full(len(nw[c]), c) for c in seen if c in nw])
        H = np.maximum(X @ h.Wr, 0); Y = np.eye(NC)[y][:, seen]
        Wo = np.linalg.solve(H.T @ H + h.lam * np.eye(M), H.T @ Y)
        ref = np.maximum(Q @ h.Wr, 0) @ Wo
        assert np.allclose(S, ref.astype(np.float32), rtol=1e-4, atol=1e-4 * np.abs(ref).max()), np.abs(S - ref).max()
    assert h.lam in [10.0 ** e for e in range(-8, 9)] and len(h.mse) == 17


@test('X3 SLDA streaming equals the official per-sample fit() loop; frozen keeps the base covariance')
def x3():
    from sklearn.covariance import OAS
    r = np.random.default_rng(5); D = 24
    Xb = (r.random((NB * 5, D)) < 0.3).astype(np.float64); yb = np.repeat(np.arange(NB), 5)
    ctx = hb.Ctx(Xb, yb, range(NB), NC, {'q': (r.random((30, D)) < 0.3).astype(np.float64)}, False, 1)
    h = hb.SLDA(ctx, 1e-4, True); hf = hb.SLDA(ctx, 1e-4, False, h.base_state)
    iX = (r.random((12, D)) < 0.3).astype(np.float64); iy = np.array([36, 38, 36, 3, 38, 36, 38, 36, 38, 36, 38, 38])
    mu, Sig = h.stream(iX, iy)
    # official loop (SLDA_Model.py fit_base + fit), transcribed
    muK = np.zeros((NC, D)); cK = np.zeros(NC)
    for k in range(NB):
        muK[k] = Xb[yb == k].mean(0); cK[k] = (yb == k).sum()
    Sigma = OAS(assume_centered=True).fit(Xb - muK[yb]).covariance_; t = len(Xb)
    for x, y in zip(iX, iy):
        xm = x - muK[y]; Sigma = (t * Sigma + np.outer(xm, xm) * t / (t + 1)) / (t + 1)
        muK[y] += (x - muK[y]) / (cK[y] + 1); cK[y] += 1; t += 1
    assert np.allclose(Sig, Sigma, rtol=1e-10, atol=1e-13)
    for c in mu:
        assert np.allclose(mu[c], muK[c], atol=1e-12)
    assert np.array_equal(hf.stream(iX, iy)[1], h.base_state['Sigma'])


@test('X4 TEEN equals the official soft_calibration; CL2N equals SimpleShot (Euclidean on centred-L2N centroids)')
def x4():
    r = np.random.default_rng(6); D = 40
    Xb = (r.random((NB * 4, D)) < 0.3).astype(np.float64); yb = np.repeat(np.arange(NB), 4)
    Q = (r.random((30, D)) < 0.3).astype(np.float64); ctx = hb.Ctx(Xb, yb, range(NB), NC, {'q': Q}, False, 1)
    Xn = (r.random((5, D)) < 0.3).astype(np.float64); seen = list(range(NB)) + [39]
    for a, tau in [(0.5, 16.0), (0.1, 16.0), (0.9, 64.0)]:
        S = hb.TEEN(ctx, a, tau).scores(hb.Sess(seen, {39: Xn}, {}))['q']
        nzf = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
        base = nzf(np.stack([Xb[yb == c].mean(0) for c in range(NB)])); cur = nzf(Xn.mean(0))
        w = np.exp(cur @ base.T * tau); w /= w.sum(); delta = nzf(w @ base)
        upd = (1 - a) * cur + a * delta
        P = nzf(np.concatenate([base, upd[None]])); ref = nzf(Q) @ P.T
        assert np.allclose(S[:, seen], ref.astype(np.float32), atol=1e-6)
    S = hb.CL2N(ctx).scores(hb.Sess(seen, {39: Xn}, {}))['q']
    xbar = Xb.mean(0); T = lambda X: (X - xbar) / np.linalg.norm(X - xbar, axis=1, keepdims=True)
    cen = np.stack([T(Xb[yb == c]).mean(0) for c in range(NB)] + [T(Xn).mean(0)])
    ref = -((T(Q)[:, None, :] - cen[None]) ** 2).sum(2)
    assert np.allclose(S[:, seen], ref.astype(np.float32), atol=1e-5)


@test('X5 choose(): first maximum, ties -> first (default)')
def x5():
    assert hb.choose([1, 2, 3], [0.5, 0.5, 0.4]) == 0 and hb.choose([1, 2, 3], [0.4, 0.5, 0.5]) == 1
    assert hb.choose(['d'], [0.0]) == 0
    for g in hb.GRIDS.values():
        assert len(set(map(str, g))) == len(g)
    assert hb.GRIDS['teen'][0] == (0.5, 16.0) and hb.GRIDS['slda'][0] == 1e-4 and hb.GRIDS['fecam'][0] == 100.0


# ------------------------------------------------------------------ U17
@test('U17 5q: session 1 scores only BASE + the one seen class (every head); differs from the V6 [:max(seen)+1] slice')
def u17():
    d = tmpdir('u17'); path = make_feat(d)
    Z, meta = load(path); Zc = dict(np.load(f'{d}/c_cont.npz'))
    cb, cc = ctxs(Z, meta, Zc)
    heads = hb.build_heads(cb, cc, meta, default_tuning(meta), True, 'acq', {})
    seed = meta['seed']
    rep = next(r for r in range(100) if vc.seq_order(seed, r)[0] != 4)       # first new class is not the last one
    first = vc.sessions_for('seq', seed, rep, list(range(NB, NC)))[0][0]
    sh = vc.shots(Z['ynp'], Z['pool_az'], seed, rep, 5, 'acq'); X = Z['Fnp'][sh[first - NB]].astype(np.float64)
    seen = list(range(NB)) + [first]
    sb = hb.Sess(seen, {first: X}, {first: (901, first)}, X, np.full(len(X), first))
    scc = hb.Sess(seen, {first: Zc['Cnp'][sh[first - NB]].astype(np.float64)}, {first: (901, first)})
    for name, h in heads.items():
        S = h.scores(scc if '_cont' in name else sb)
        for q, M in S.items():
            fin = np.where(np.isfinite(M).all(0))[0].tolist(); ninf = np.where(np.isneginf(M).all(0))[0].tolist()
            assert fin == sorted(seen) and sorted(fin + ninf) == list(range(NC)), (name, q, fin)
    # end-to-end JSON: seen lists and per-class keys
    tun = default_tuning(meta, None); tun.update(seed=seed, features_meta_sha=meta['sha'], keys_read_cont=None)
    vc.atomic_json(f'{d}/tun.json', tun)
    run([path, '--out-dir', d, '--tuning', f'{d}/tun.json', '--no-continuous', '--cases', '5q', '--repeats', '2'])
    res = json.load(open(f'{d}/host_plain.json'))
    for rr in res['runs']:
        s1 = rr['sessions'][1]; assert s1['seen'] == list(range(NB)) + [rr['order'][0]]
        assert len(rr['sessions']) == 6 and rr['sessions'][-1]['seen'][NB:] == rr['order']
        for name in res['config']['readouts']:
            assert set(s1['test30'][name]['per_class']) == {str(c) for c in s1['seen']}, name
    # constructed case: V6 cl2n with the slice [:max(seen)+1] lets unseen classes (zero prototypes) win
    Dm = 8; Xb = np.zeros((NB * 2, Dm)); Xb[:, 0] = 1; Xb[::2, 1] = 1; yb = np.repeat(np.arange(NB), 2)
    for c in range(NB):
        Xb[2 * c:2 * c + 2, 2 + c % 6] = 1
    # second query (class 38) and the class-38 shot are all-zero vectors: centred, they point along -mean, which is
    # exactly the V6 prototype of every unseen class (M = 0 -> nz(0 - mu)), so 35, 36, 37 tie with 38 under V6.
    Q = np.zeros((2, Dm)); Q[0, 0] = Q[0, 2] = 1; yq = np.array([0, 38]); Xn = np.zeros((1, Dm))
    seen = list(range(NB)) + [38]
    ctx = hb.Ctx(Xb, yb, range(NB), NC, {'q': Q}, True, 1)
    S7 = hb.CL2N(ctx).scores(hb.Sess(seen, {38: Xn}, {}))['q']
    v7 = vc.evaluate(S7, yq, seen, list(range(NB)), [38])
    mu = Xb.mean(0); nzf = lambda M_: M_ / np.maximum(np.linalg.norm(M_, axis=-1, keepdims=True), 1e-9)
    M6 = np.zeros((NC, Dm))
    for c in range(NB):
        M6[c] = Xb[yb == c].mean(0)
    M6[38] = Xn.mean(0)
    S6 = nzf(Q - mu) @ nzf(M6 - mu).T                                        # V6 host_baselines.py scores('cl2n')
    P6 = S6[:, :max(seen) + 1]                                               # V6 line 40 slice: includes 35, 36, 37
    ism = P6 == P6.max(1, keepdims=True); v6_new = float(ism[1, 38] / ism[1].sum())
    assert ism[1, 35:38].all() and P6.argmax(1)[1] == 35, P6[1]             # unseen classes win (tie) under V6
    assert abs(v6_new - 0.25) < 1e-12 and v7['new']['exp'] == 1.0 and np.isneginf(S7[:, 35:38]).all()


# ------------------------------------------------------------------ U18
@test('U18 every head recovers labels on a separable 40-class set (> 0.99, internal); FeCAM constant bit no NaN; '
      'slda_frozen == slda without shots')
def u18():
    d = tmpdir('u18'); path = make_feat(d, sep=True, n_tr=40, n_pool=60, n_te=25, D=800, cont_neg=False)
    Z, meta = load(path); Zc = dict(np.load(f'{d}/c_cont.npz'))
    cb, cc = ctxs(Z, meta, Zc)
    heads = hb.build_heads(cb, cc, meta, default_tuning(meta, 0.5), True, 'acq', {})
    seed = meta['seed']; NEW = list(range(NB, NC)); y = Z['yte']
    for aug, K in [(False, 5), (True, 5), (False, 1), (True, 1), (False, 10)]:
        sh = {c + NB: v for c, v in vc.shots(Z['ynp'], Z['pool_az'], seed, 0, K, 'acq').items()}
        smp = lambda F, Fa, c: np.concatenate([F[sh[c]], Fa[sh[c]].reshape(-1, F.shape[1])]).astype(np.float64) if aug else F[sh[c]].astype(np.float64)
        new = {c: smp(Z['Fnp'], Z['Fnp_aug'], c) for c in NEW}; keys = {c: (900, int(aug), K, c) for c in NEW}
        iX = np.concatenate([new[c] for c in NEW]); iy = np.concatenate([np.full(len(new[c]), c) for c in NEW])
        sb = hb.Sess(list(range(NC)), new, keys, iX, iy)
        sc = hb.Sess(list(range(NC)), {c: smp(Zc['Cnp'], Zc['Cnp_aug'], c) for c in NEW}, keys)
        for h in heads.values():
            if hasattr(h, 'reset'):
                h.reset()
        for name, h in heads.items():
            S = h.scores(sc if '_cont' in name else sb)['test30']
            acc = vc.evaluate(S, y, list(range(NC)), list(range(NB)), NEW)['all']['exp']
            assert acc > 0.99, (name, aug, K)                                  # internal only, never printed
    # FeCAM: a class-constant bit (and one constant in every class) gives finite scores
    Xb = Z['Ftr'].copy(); Xb[:, 0] = 1; Xb[Z['ytr'] == 3, 5] = 0; Xb[Z['ytr'] == 4, 6] = 1
    ctx2 = hb.Ctx(Xb, Z['ytr'], range(NB), NC, {'q': Z['Fte']}, True, 1)
    Xn = Z['Fnp'][:5].astype(np.float64); Xn[:, 9] = 1
    for g in (1.0, 100.0):
        S = hb.FeCAM(ctx2, g, 0.5).scores(hb.Sess(list(range(NB)) + [35], {35: Xn}, {35: 'k'}))['q']
        assert np.isfinite(S[:, :36]).all()
    s0 = hb.Sess(list(range(NB)), {}, {}, None, None)
    a, b = heads['slda'].scores(s0), heads['slda_frozen'].scores(s0)
    assert all(np.array_equal(a[q], b[q]) for q in a)


# ------------------------------------------------------------------ U19
@test('U19 tuning reads only base Ftr/Fva (key guard + index sets); independent of new-class/test arrays; '
      'deterministic; default chosen on ties')
def u19():
    d = tmpdir('u19'); path = make_feat(d, n_tr=40, n_va=10)
    run([path, '--out-dir', d, '--tune']); t1 = json.load(open(f'{d}/host_tuning.json'))
    assert set(t1['keys_read']) <= hb.TUNE_KEYS and set(t1['keys_read_cont']) <= hb.TUNE_KEYS_CONT
    Z, meta = load(path)
    pn, pb = t1['pseudo_new_base_idx'], t1['pseudo_base_idx']
    assert len(pn) == 5 and sorted(pn + pb) == list(range(NB))
    for s in t1['rows_read']['Ftr_shots']:
        for c, rows in s.items():
            assert len(rows) == 5 and all(int(Z['ytr'][i]) in pn for i in rows)
            az = [int(Z['tr_az'][i]) for i in rows]
            assert all(vc.circ(a, b) >= 10 for a, b in itertools.combinations(az, 2))
    rb = np.where(np.isin(Z['ytr'], pb))[0]; assert t1['rows_read']['Ftr_pseudo_base'] == vc.sha_array(rb)
    # the guard raises on any other key
    g = hb.KeyGuard(path, hb.TUNE_KEYS)
    for k in ('Fnp', 'Fnp_aug', 'Fte', 'Fte45', 'ynp', 'pool_az', 'yte'):
        try:
            g[k]; raise AssertionError(f'guard did not raise on {k}')
        except PermissionError:
            pass
    # replace every new-class and test array by different data: identical choices and criteria
    Z2 = dict(Z); r = np.random.default_rng(99)
    for k in ('Fnp', 'Fnp_aug', 'Fte', 'Fte45'):
        Z2[k] = (r.random(Z[k].shape) < 0.5).astype(np.uint8)
    d2 = tmpdir('u19b'); vc.atomic_npz(f'{d2}/f_clite.npz', **Z2); shutil.copy(path[:-4] + '.json', f'{d2}/f_clite.json')
    Zc = dict(np.load(f'{d}/c_cont.npz')); Zc['Cte'] = Zc['Cte'] * 0 + 7; vc.atomic_npz(f'{d2}/c_cont.npz', **Zc)
    run([f'{d2}/f_clite.npz', '--out-dir', d2, '--tune']); t2 = json.load(open(f'{d2}/host_tuning.json'))
    run([path, '--out-dir', d, '--tune']); t3 = json.load(open(f'{d}/host_tuning.json'))
    for t in (t2, t3):
        for k in ('heads', 'chosen', 'defaults', 'rows_read', 'pseudo_new_base_idx'):
            assert t[k] == t1[k], k
    # ties: on separable data every grid value reaches pseudo-HA 1 -> the default is chosen
    d3 = tmpdir('u19c'); p3 = make_feat(d3, sep=True, D=800, cont_neg=False)
    run([p3, '--out-dir', d3, '--tune']); t4 = json.load(open(f'{d3}/host_tuning.json'))
    for h in hb.TUNED:
        hh = t4['heads'][h]
        if len(set(hh['pseudo_HA'])) == 1:
            assert hh['chosen_is_default'] and hh['chosen'] == hh['grid'][0], h
    n_tied = sum(len(set(t4['heads'][h]['pseudo_HA'])) == 1 for h in hb.TUNED)
    assert n_tied >= 3, n_tied
    assert t4['heads']['fecam_cont']['tukey'] == 0.5 and t1['heads']['fecam_cont']['tukey'] is None


# ------------------------------------------------------------------ U2(ii)
@test('U2(ii) host shots and 5q orders == chip shots for the same seed/rep/K/shot_mode (incl. fscil_chip_v7 sw run)')
def u2ii():
    d = tmpdir('u2'); path = make_feat(d)
    Z, meta = load(path); seed = meta['seed']
    tun = default_tuning(meta); tun.update(seed=seed, features_meta_sha=meta['sha'], keys_read_cont=None)
    vc.atomic_json(f'{d}/tun.json', tun)
    for sm in ('acq', 'file'):
        run([path, '--out-dir', d, '--tuning', f'{d}/tun.json', '--no-continuous', '--cases', '1s,5s,10s,5q',
             '--repeats', '2', '--shot-mode', sm, '--aug-shots'])
        res = json.load(open(f"{d}/host_aug{'_file' if sm == 'file' else ''}.json"))
        for rr in res['runs']:
            ref = {str(c + NB): v for c, v in vc.shots(Z['ynp'], Z['pool_az'], seed, rr['rep'], rr['K'], sm).items()}
            assert rr['shots'] == ref and rr['shot_mode'] == sm
            if rr['mode'] == 'seq':
                assert rr['order'] == [NB + i for i in vc.seq_order(seed, rr['rep'])]
    # the chip script itself (software backend), same features
    cd = f'{d}/chip'
    p = subprocess.run([PY, f'{EXP}/fscil_chip_v7.py', path, '--arm', 'F_sw', '--out-dir', cd, '--repeats', '2',
                        '--cases', '1s,5s,10s,5q'], env=ENV, capture_output=True, text=True, cwd=vc.REPO)
    assert p.returncode == 0, p.stderr[-3000:]
    chip = json.load(open(f'{cd}/F_sw.json')); host = json.load(open(f'{d}/host_aug.json'))
    key = lambda rr: (rr['rep'], rr['K'], rr['mode'])
    hm = {key(rr): rr for rr in host['runs']}
    assert len(chip['runs']) == len(host['runs']) == 8
    for rr in chip['runs']:
        h = hm[key(rr)]; assert rr['shots'] == h['shots'] and rr['order'] == h['order'], key(rr)


# ------------------------------------------------------------------ resume
@test('R resume: kill -9 after checkpoint r3, restart -> JSON byte-identical to an uninterrupted run; scores equal')
def resume():
    d = tmpdir('res'); path = make_feat(d)
    run([path, '--out-dir', d, '--tune'])
    a, b = f'{d}/A', f'{d}/B'
    args = lambda o: [path, '--out-dir', o, '--tuning', f'{d}/host_tuning.json', '--cases', '1s,5s,10s,5q',
                      '--repeats', '6', '--aug-shots']
    run(args(a))
    p = subprocess.Popen([PY, SCRIPT] + args(b), env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=vc.REPO)
    t0 = time.time()
    while not os.path.exists(f'{b}/ckpt/host_aug.r3.json'):
        assert p.poll() is None and time.time() - t0 < 900, 'run ended or hung before rep 3'
        time.sleep(0.05)
    p.send_signal(signal.SIGKILL); p.wait()
    assert not os.path.exists(f'{b}/host_aug.json')
    run(args(b))
    ja, jb = open(f'{a}/host_aug.json', 'rb').read(), open(f'{b}/host_aug.json', 'rb').read()
    assert ja == jb, 'JSON differs after resume'
    sa, sb = np.load(f'{a}/host_aug_scores.npz'), np.load(f'{b}/host_aug_scores.npz')
    assert sorted(sa.files) == sorted(sb.files) and all(np.array_equal(sa[k], sb[k]) for k in sa.files)
    res = json.loads(ja); n_ro = len(res['config']['readouts'])
    assert len(sa.files) == 6 * 2 * n_ro and all(sa[k].dtype == np.float32 and sa[k].shape == (1000, 40) for k in sa.files)
    assert len(res['runs']) == 24 and set(res['config']['readouts']) >= {'ncm', 'slda', 'slda_frozen', 'fecam', 'ranpac',
        'multiproto10', 'logreg', 'nn1', 'ncm_cont', 'fecam_cont', 'teen_default', 'ridge_default'}


@test('U16 no accuracy print: host_baselines_v7.py prints progress lines only')
def u16():
    src = open(SCRIPT).read()
    prints = [l.strip() for l in src.splitlines() if 'print(' in l]
    assert len(prints) == 3 and all(any(w in l for w in ('done', 'written')) for l in prints), prints
    for bad in ('acc', 'exp', 'HA', 'new', 'base'):
        assert not any(f"['{bad}']" in l or f'{bad}=' in l for l in prints), bad


# ------------------------------------------------------------------ timing at real size
@test('T-time real-size synthetic fold (5,600 / 1,400 / 1,000 pool / 16,000 + 16,000 test, D 2048, occupancy ~0.17): '
      'projected host time per fold <= 2.7 h at 8 threads')
def ttime():
    d = f'{TMP}/host_time'
    if not os.path.exists(f'{d}/c_cont.npz'):
        make_feat(d, n_tr=160, n_va=40, n_pool=200, n_te=400, n_te45=400, D=2048, occ_add=0.05, gen=11)
    Z, meta = load(f'{d}/f_clite.npz'); occ = float(Z['Ftr'].mean())
    assert 0.14 < occ < 0.20, occ
    out = {'occupancy': occ, 'threads': 8, 'loadavg_start': os.getloadavg()}
    t0 = time.perf_counter(); run([f'{d}/f_clite.npz', '--out-dir', d, '--tune', '--threads', '8'])
    out['tune_s'] = time.perf_counter() - t0
    for aug in (False, True):
        tag = 'host_aug' if aug else 'host_plain'
        shutil.rmtree(f'{d}/ckpt', ignore_errors=True)
        t0 = time.perf_counter()
        run([f'{d}/f_clite.npz', '--out-dir', d, '--repeats', '2', '--threads', '8'] + (['--aug-shots'] if aug else []))
        wall = time.perf_counter() - t0
        T = json.load(open(f'{d}/{tag}_timing.json')); rep_s = [r['rep_s'] for r in T['reps']]
        out[tag] = dict(wall_2reps_s=wall, rep_s=rep_s, init_s=wall - sum(rep_s), init=T['init'],
                        per_head_rep0={k: v for k, v in T['reps'][0].items() if k != 'rep_s'},
                        scores_npz_MB=os.path.getsize(f'{d}/{tag}_scores.npz') / 2 ** 20,
                        json_MB=os.path.getsize(f'{d}/{tag}.json') / 2 ** 20)
    proj = out['tune_s']
    for tag in ('host_plain', 'host_aug'):
        o = out[tag]; per = float(np.mean(o['rep_s']))
        o['projected_acq_R30_s'] = o['init_s'] + 30 * per; o['projected_file_R10_s'] = o['init_s'] + 10 * per
        proj += o['projected_acq_R30_s'] + o['projected_file_R10_s']
        o['projected_scores_GB_R30'] = o['scores_npz_MB'] / 2 * 30 / 1024
    out['projected_fold_h'] = proj / 3600; out['loadavg_end'] = os.getloadavg()
    os.makedirs(EVID, exist_ok=True); vc.atomic_json(f'{EVID}/host_timing_realsize.json', out)
    assert out['projected_fold_h'] <= 2.7, out['projected_fold_h']


if __name__ == '__main__':
    os.makedirs(TMP, exist_ok=True)
    sys.exit(run_all(globals(), only=sys.argv[1:] or None))
