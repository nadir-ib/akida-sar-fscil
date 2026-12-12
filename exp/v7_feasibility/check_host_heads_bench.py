"""V7 fizibilite F10: host baslari (SLDA, FeCAM onbellekli, ridge, lojistik regresyon lbfgs, Hamming 1-NN) V7 boyutlarinda
SENTETIK 2048-bit veriyle: calisma suresi ve tepe bellek. Gercek veri okunmaz; dogruluk raporlanmaz (yalniz sentetik akil kontrolu).
Boyutlar: taban egitim 35x160=5600, val 35x40=1400, shot K=5 x 5 yeni (duz 25 / art. 125), sorgu 16 000 (test_30) [+16 000 test_45].
Kullanim: check_host_heads_bench.py OUT.json [NQ] [DROP ADD]  (DROP/ADD: gurultu; varsayilan 0.35/0.03 kolay, 0.75/0.13 zor)"""
import os, sys, json, time, resource, warnings
import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from sklearn.linear_model import LogisticRegression
import sklearn, scipy, threadpoolctl

OUT = sys.argv[1]; NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 16000
DROP, ADD = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.35, 0.03)
DIM, NC, NB, K = 2048, 40, 35, 5
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
r = np.random.default_rng(20261008)
sup = (r.random((8, DIM)) < 0.2).astype(np.uint8)
proto = np.array([np.where(r.random(DIM) < 0.3, (r.random(DIM) < 0.2).astype(np.uint8), sup[c % 8]) for c in range(NC)])


def noisy(c, n, drop=None, add=None):
    drop = DROP if drop is None else drop; add = ADD if add is None else add
    Z = np.repeat(proto[c][None], n, 0); Z = np.where(r.random(Z.shape) < drop, 0, Z); Z = np.where(r.random(Z.shape) < add, 1, Z)
    return Z.astype(np.float32)


Xtr = np.concatenate([noisy(c, 160) for c in range(NB)]); ytr = np.repeat(np.arange(NB), 160)
Xva = np.concatenate([noisy(c, 40) for c in range(NB)]); yva = np.repeat(np.arange(NB), 40)
Xs = {'plain': np.concatenate([noisy(c, K) for c in range(NB, NC)]), 'aug': np.concatenate([noisy(c, 5 * K) for c in range(NB, NC)])}
ys = {'plain': np.repeat(np.arange(NB, NC), K), 'aug': np.repeat(np.arange(NB, NC), 5 * K)}
Xq = np.concatenate([noisy(c, NQ // NC) for c in range(NC)]); yq = np.repeat(np.arange(NC), NQ // NC)
res = {'NQ': NQ, 'noise_drop_add': [DROP, ADD], 'occupancy': float(Xtr.mean()), 'DIM': DIM, 'versions': {'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
       'blas_threads': [d.get('num_threads') for d in threadpoolctl.threadpool_info()], 'loadavg_start': os.getloadavg(), 'heads': {}}
acc = lambda S: float((S.argmax(1) == yq).mean())
T = lambda: time.perf_counter()


def rec(name, **kw):
    kw['rss_peak_GB_so_far'] = rss(); res['heads'].setdefault(name, {}).update(kw); print(name, json.dumps(kw), flush=True)


# ---------- SLDA (gemeinsame Kovarianz, ε=1e-4, shot ile guncelleme) ----------
t0 = T()
mu_b = np.stack([Xtr[ytr == c].mean(0) for c in range(NB)]).astype(np.float64)
R = Xtr - mu_b[ytr]; S_b = (R.T.astype(np.float64) @ R) ; n_b = len(Xtr)
t_base = T() - t0
for mode in ('plain', 'aug'):
    t0 = T()
    X, y = Xs[mode], ys[mode]
    mu_n = np.stack([X[y == c].mean(0) for c in range(NB, NC)]).astype(np.float64); Rn = X - mu_n[y - NB]
    Sig = (S_b + Rn.T.astype(np.float64) @ Rn) / (n_b + len(X)); Sig = (1 - 1e-4) * Sig + 1e-4 * np.eye(DIM)
    mu = np.concatenate([mu_b, mu_n]); Wl = cho_solve(cho_factor(Sig), mu.T)
    S = Xq.astype(np.float64) @ Wl - 0.5 * (mu * Wl.T).sum(1)
    rec('slda', **{f'{mode}_per_session_s': T() - t0, 'base_cache_s': t_base, f'{mode}_synthetic_acc': acc(S)})

# ---------- FeCAM (sinif basina kovaryans, kuculme g1=g2=100?, korelasyon normalizasyonu, Tukey lambda=0.5 = ikilide kimlik) ----------
G1 = G2 = 100.0


def fecam_prec(Xc):
    mu = Xc.mean(0).astype(np.float64); C = np.cov(Xc.astype(np.float64), rowvar=False) if len(Xc) > 1 else np.zeros((DIM, DIM))
    d = np.diag(C).mean(); off = (C.sum() - np.trace(C)) / (DIM * (DIM - 1))
    C = C + G1 * d * np.eye(DIM) + G2 * off * (1 - np.eye(DIM))
    s = np.sqrt(np.diag(C)); C = C / s[:, None] / s[None]
    L = cholesky(np.linalg.inv(C), lower=True)
    return mu, L, s


def maha(Q, mu, L, s):
    Z = ((Q - mu) / s) @ L; return np.einsum('ij,ij->i', Z, Z)


t0 = T(); Qd = Xq.astype(np.float64)
base_prec = [fecam_prec(Xtr[ytr == c]) for c in range(NB)]
t_prec = T() - t0; t1 = T()
Db = np.stack([maha(Qd, *p) for p in base_prec], 1)
t_dist = T() - t1
mem_cache = sum(p[1].nbytes for p in base_prec) / 1024 ** 3
for mode in ('plain', 'aug'):
    t0 = T(); X, y = Xs[mode], ys[mode]
    Dn = np.stack([maha(Qd, *fecam_prec(X[y == c])) for c in range(NB, NC)], 1)
    S = -np.concatenate([Db, Dn], 1)
    rec('fecam', **{f'{mode}_per_session_s': T() - t0, 'base_prec_cache_s': t_prec, 'base_dist_cache_s': t_dist,
                    'cache_GB': mem_cache, f'{mode}_synthetic_acc': acc(S)})
del base_prec

# ---------- ridge (sinif dengeli, lambda secimi val uzerinde, Gram onbellegi) ----------
t0 = T()
wb = np.ones(len(Xtr)); Xd = Xtr.astype(np.float64)
Gb = (Xd * wb[:, None]).T @ Xd; Yb = np.eye(NC)[ytr]; Bb = (Xd * wb[:, None]).T @ Yb
lam_sc = {}
for lam in (0.1, 1, 10, 100, 1000):
    Wr = cho_solve(cho_factor(Gb + lam * np.eye(DIM)), Bb[:, :NB]); lam_sc[lam] = float(((Xva @ Wr).argmax(1) == yva).mean())
t_sel = T() - t0; lam = max(lam_sc, key=lambda k: (lam_sc[k], -k))
for mode in ('plain', 'aug'):
    t0 = T(); X, y = Xs[mode].astype(np.float64), ys[mode]
    wn = np.full(len(X), 160 / (len(X) / (NC - NB)))  # sinif dengeli: her yeni sinif toplam agirligi taban sinifina esit
    G_ = Gb + (X * wn[:, None]).T @ X; B_ = Bb + (X * wn[:, None]).T @ np.eye(NC)[y]
    Wr = cho_solve(cho_factor(G_ + lam * np.eye(DIM)), B_); S = Xq @ Wr
    rec('ridge', **{f'{mode}_per_session_s': T() - t0, 'lambda_selection_s': t_sel, 'lambda': lam, f'{mode}_synthetic_acc': acc(S)})

# ---------- lojistik regresyon (lbfgs, class_weight=balanced, C secimi val'de) ----------
MI = 2000
t0 = T(); c_sc = {}; c_it = {}
for C in (0.01, 0.1, 1, 10):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        lr = LogisticRegression(C=C, solver='lbfgs', max_iter=MI, class_weight='balanced').fit(Xtr, ytr)
    c_sc[C] = float(lr.score(Xva, yva)); c_it[C] = [int(np.max(lr.n_iter_)), any('converge' in str(x.message) for x in w)]
t_csel = T() - t0; Cb = max(c_sc, key=lambda k: (c_sc[k], -k))
for mode in ('plain', 'aug'):
    t0 = T(); X = np.concatenate([Xtr, Xs[mode]]); y = np.concatenate([ytr, ys[mode]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        lr = LogisticRegression(C=Cb, solver='lbfgs', max_iter=MI, class_weight='balanced').fit(X, y)
    tf = T() - t0; S = lr.decision_function(Xq)
    rec('logreg', **{f'{mode}_per_session_s': T() - t0, f'{mode}_fit_s': tf, f'{mode}_n_iter': int(np.max(lr.n_iter_)),
                     f'{mode}_convergence_warning': any('converge' in str(x.message) for x in w), 'C_selection_s': t_csel, 'C': Cb,
                     'C_grid_iters_and_warn': {str(k): v for k, v in c_it.items()}, 'max_iter': MI, f'{mode}_synthetic_acc': acc(S)})

# ---------- Hamming 1-NN (taban egitim + shot) ----------
for mode in ('plain', 'aug'):
    t0 = T(); R_ = np.concatenate([Xtr, Xs[mode]]); yR = np.concatenate([ytr, ys[mode]])
    best = np.full(len(Xq), np.inf); lab = np.zeros(len(Xq), int); n_R = R_.sum(1)
    for i in range(0, len(Xq), 4000):
        Q = Xq[i:i + 4000]; D = Q.sum(1)[:, None] + n_R[None] - 2 * (Q @ R_.T)   # Hamming = |q|+|r|-2 q.r
        j = D.argmin(1); best[i:i + 4000] = D[np.arange(len(Q)), j]; lab[i:i + 4000] = yR[j]
    rec('knn1', **{f'{mode}_per_session_s': T() - t0, f'{mode}_synthetic_acc': float((lab == yq).mean())})
res['rss_peak_GB'] = rss(); res['loadavg_end'] = os.getloadavg()
tmp = OUT + '.tmp'; json.dump(res, open(tmp, 'w'), indent=1); os.replace(tmp, OUT)
print('[F10] peak RSS GB', res['rss_peak_GB'], flush=True)
