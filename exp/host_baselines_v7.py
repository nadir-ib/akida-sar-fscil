"""V7 host heads on the chip's binary features (c1 PLAN §4.8, D-HOST, D-TUNE, R6, R15, R16, R25; FINAL_PLAN A14, A16;
schema exp/V7_SCHEMA.md). Same features, same shots (v7_common.shots, 'acq' or 'file'), same 5q orders
(v7_common.sessions_for) and same copies (Fnp_aug) as the chip arms. Every head scores the SEEN classes only in every
session (the V6 bug host_baselines.py:40 sliced [:max(seen)+1], which let unseen new classes compete). Scores are
float32; accuracy is v7_common.evaluate (exact tie credit, no RNG). Nothing here prints an accuracy.

Usage (one fold, run by the runner in this order):
  host_baselines_v7.py FEAT/f_clite.npz --out-dir EOC_f{f}/host --tune          # base classes only -> host_tuning.json
  host_baselines_v7.py FEAT/f_clite.npz --out-dir EOC_f{f}/host [--aug-shots] [--shot-mode acq|file]
Outputs: host_{plain|aug}[_file].json (+ .meta.json), host_..._scores.npz, host_..._timing.json, ckpt/ (per repeat).

Heads (readout names = V7_SCHEMA host READOUTs). "Read" = I opened the source and read the passage; file paths are
relative to the repo. Official code was downloaded to docs/paper/evidence/v7_g1_host/lit/ (8 Oct 2026).
  ncm          cosine to the class mean of the raw binary features (primary comparator, untuned; V6 definition).
  cl2n         SimpleShot CL2N (Wang et al. 2019, sources/Wang2019_SimpleShot_CL2N.txt, read §2-2.1): subtract the
               base-training mean, L2-normalise each feature vector, centroid = mean of the transformed support
               vectors, score = -squared Euclidean distance. (V6 used the cosine to the centred raw mean; changed to the
               paper's rule.) Untuned.
  teen         TEEN (Wang et al. NeurIPS 2023, sources/Wang2023_NeurIPS_TEEN.txt, read Eq. 4-7 and App. "α = 0.5, τ = 16
               for miniImageNet and CUB200, α = 0.1, τ = 16 for CIFAR100"; official code models/teen/Network.py
               soft_calibration read): c̄n = (1-α)·nz(cn) + α·nz(Σ_b softmax(τ·cos(cn, cb)) nz(cb)), cosine scores.
               NOTE α weights the BASE term (V6 weighted the new prototype by α; identical only at α = 0.5).
               Literature default (α, τ) = (0.5, 16); tuned.
  binproto     top-W bits of the class mean (stable order), score = popcount(x AND proto), W = vendor W from meta.
  slda         Deep SLDA (Hayes & Kanan, CVPRW 2020, arXiv:1909.01520, read Eq. 2-7 and §4.3; official
               SLDA_Model.py read): base covariance = OAS estimate of the within-class residuals of base training
               (fit_base), then the plastic-covariance streaming update Eq. 4-5 for every presented new sample in the
               chip's presentation order (v7_common.presentation, stream 'present'); x - mu uses the class mean BEFORE
               the update, which is 0 for a class's first sample (as in the official code); Λ = [(1-ε)Σ + εI]^-1,
               score = x·Λµk - ½ µk·Λµk. Literature default ε = 1e-4; tuned. NAMED PRIMARY SLDA variant (streaming).
  slda_frozen  same, covariance frozen after the base session ("SLDA (Fixed Σ)"), same ε as slda.
  fecam        FeCAM (Goswami et al. NeurIPS 2023, sources/Goswami2023_NeurIPS_FeCAM.txt, read Eq. 7-10, Alg. 1,
               App. "For all the few-shot CIL settings ... γ1 = 100 and γ2 = 100", Tukey λ = 0.5): per-class covariance of
               the Tukey-transformed features, shrinkage Eq. 8 (once, Alg. 1 line 9) BEFORE correlation normalisation
               Eq. 7, squared Mahalanobis distance Eq. 10 between Tukey(x) and Tukey(µ) (µ = mean of raw features, Alg. 1
               line 6). Tukey x^0.5 is the identity on {0,1} features but NOT on the prototype (sqrt of the bit
               frequency). Implemented exactly through the push-through/Woodbury identity (covariance = cI + low rank),
               so base classes are cached as distance matrices, not inverses. A class with one sample (K1 plain) has a
               zero covariance; normalising any c·I gives I, so its matrix is I (squared Euclidean). Differences from
               the official code (models/base.py), kept to the paper: code L2-normalises x and µ before the distance,
               shrinks twice, and averages only non-zero off-diagonal entries. Literature default γ1 = γ2 = 100; tuned.
  ridge        class-balanced least squares to one-hot targets (no bias; base samples weight 1, each new sample
               weight n̄_base/n_c), score = x·W (bench definition, exp/v7_feasibility/check_host_heads_bench.py).
               No literature default exists; '_default' = the protocol-draft rule (λ ∈ {0.1, 1, 10, 100, 1000} by
               closed-set accuracy on base validation, ties -> first); tuned.
  ranpac       RanPAC Phase 2 only (McDonnell et al. NeurIPS 2023, arXiv:2307.02251, read §4.3, Eq. 4-5, App. C.1;
               official RanPAC.py read): M = 10,000 random N(0,1) projections (stream 'ranpac'), ReLU, ridge
               Wo = (G + λI)^-1 C, score = h·Wo. λ by the paper's rule (80:20 split, λ ∈ {1e-8 .. 1e8}, min MSE) applied
               once to the BASE session; per-session re-selection is undefined for 1-25 shots, so λ is then fixed.
               Computed exactly in the dual (n < M): Wo = H^T (HH^T + λI)^-1 Y. Phase 1 (PETL) does not apply.
  multiproto10 R25: per class 10 k-means++ centres (sklearn KMeans, n_init 1, Lloyd; seeds from stream 'multiproto')
               on the binary features; new classes on shots(+copies), at most #distinct samples centres (the samples
               themselves when there are <= 10); score = max cosine over the class's centres. k-means with m = 10:
               Zhang et al., Sensors 26:979 (2026), docs/paper/evidence/v7_prereg/arena/c1/lit_b/Zhang2026_Sensors_MPFR.txt
               (read: "K-means clustering ... with m clusters", "m = 10"); the max-cosine readout is the R25 design.
  logreg       multinomial logistic regression (lbfgs, class_weight balanced, max_iter 2000), refit in every session
               on base training + all seen shots(+copies). Label: "joint/exemplar reference". '_default' = the
               protocol-draft rule (C ∈ {0.01, 0.1, 1, 10} by closed-set base-validation accuracy); tuned.
  nn1          Hamming 1-NN over base training + shots(+copies); class score = max over the class's exemplars of
               -Hamming (exact integers; exact tie credit). Label: "exemplar reference". Untuned.
  ncm_cont, fecam_cont   the same on the continuous features (c_cont.npz). Tukey is applied to the continuous
               features only if base training has no negative value (FeCAM App.: no Tukey for features with negative
               values); fecam_cont γ is tuned on the continuous base data with the same pseudo split.
  <head>_default  every tuned head at its literature (or protocol-draft) default (R6 sensitivity).

--tune (D-TUNE, R6): pseudo-incremental split on BASE data only. 5 of the 35 base types (stream 'pseudo') are
pseudo-new; their K = 5 shots are acquisition-distinct TRAINING files (v7_common.shots_acq on tr_az, shot stream
with rep = 1000 + p so that no real repeat's generator is reused); pseudo-base = the other 30 types (all their
training rows); queries = band-validation images (Fva) of all 35 types; one step session; criterion pseudo-HA
(exact ties); 5 pseudo-repeats; grids are pre-declared with the default FIRST and ties go to the first.
Choices the plan leaves open, fixed here:
  * Tuning uses PLAIN shots only: base training rows have no shifted copies (Fnp_aug exists only for the new pool),
    so the choice is applied to both the plain and the augmented runs.
  * One fixed set of pseudo-new types per fold (S14 "fixed seed"); the 5 pseudo-repeats vary the shots.
  * SLDA presentation order in tuning: v7_common.presentation with stream ('pseudo', seed, 1, p).
  * --tune reads only Ftr, ytr, tr_az, Fva, yva (and Ctr, Cva): the npz is opened through a key guard that raises
    on any other key; accessed keys and row index sets are written to host_tuning.json.
"""
import os, sys, json, time, argparse, warnings, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_common as vc

C = vc.C
PSEUDO_REP0 = 1000                   # pseudo-repeat p uses the shots stream at rep = 1000 + p (real reps are 0..29)
N_PSEUDO_REPS, N_PSEUDO_NEW, K_PSEUDO = 5, 5, 5
SHOT_CODE = {'acq': 0, 'file': 1}
LIT = {                              # literature defaults (see docstring for what was read)
    'teen': dict(alpha=0.5, tau=16.0),
    'slda': dict(eps=1e-4),
    'fecam': dict(gamma=100.0, tukey=0.5),
    'ranpac': dict(M=C['RANPAC_M'], lam_grid=[10.0 ** e for e in range(-8, 9)], split=0.8),
    'multiproto10': dict(k=C['MULTIPROTO_K']),
}
GRIDS = {                            # default FIRST; remaining values in ascending order; ties -> first
    'teen': [(0.5, 16.0)] + [(a, t) for a in (0.1, 0.3, 0.5, 0.7, 0.9) for t in (8.0, 16.0, 32.0, 64.0) if (a, t) != (0.5, 16.0)],
    'slda': [1e-4, 1e-3, 1e-2, 1e-1, 0.5],
    'fecam': [100.0, 1.0, 10.0, 1000.0],
    'fecam_cont': [100.0, 1.0, 10.0, 1000.0],
    'ridge': [0.1, 1.0, 10.0, 100.0, 1000.0],      # reordered at run time: protocol-draft default first
    'logreg': [0.01, 0.1, 1.0, 10.0],             # idem
}
TUNED = ('teen', 'slda', 'fecam', 'ridge', 'logreg', 'fecam_cont')
LOGREG_MAX_ITER = 2000
TUNE_KEYS = {'Ftr', 'ytr', 'tr_az', 'Fva', 'yva', 'va_az'}
TUNE_KEYS_CONT = {'Ctr', 'Cva'}


def nz(M):
    M = np.asarray(M, np.float64)
    return M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-12)


def full_scores(Sseen, seen, NC):
    """(N, |seen|) -> (N, NC) float32 with -inf for unseen classes; NaN/inf in seen columns aborts."""
    Sseen = np.asarray(Sseen, np.float64)
    if not np.all(np.isfinite(Sseen)):
        raise FloatingPointError('non-finite host score')
    S = np.full((len(Sseen), NC), -np.inf, np.float32); S[:, list(seen)] = Sseen.astype(np.float32)
    return S


def choose(grid, crit):
    """Index of the first maximum (exact float comparison): ties -> first grid entry (the default)."""
    crit = [float(c) for c in crit]; best = max(crit)
    return next(i for i, c in enumerate(crit) if c == best)


class KeyGuard:
    """Read-only view of an npz that raises on any key outside `allowed` and records the keys read (U19)."""
    def __init__(self, path, allowed):
        self.z = np.load(path); self.allowed = set(allowed); self.read = set()

    def __getitem__(self, k):
        if k not in self.allowed:
            raise PermissionError(f'--tune may not read {k}')
        self.read.add(k); return self.z[k]


# ------------------------------------------------------------------ context and session
class Ctx:
    """Base data and query sets of one feature space. Labels: base classes `base`, all classes 0..NC-1."""
    def __init__(self, Xb, yb, base, NC, queries, binary=True, seed=0):
        self.Xb = np.asarray(Xb, np.float64); self.yb = np.asarray(yb); self.base = [int(c) for c in base]
        self.NC = int(NC); self.D = self.Xb.shape[1]; self.binary = binary; self.seed = int(seed)
        self.Q = {k: np.asarray(v, np.float64) for k, v in queries.items()}
        if binary:
            self.Xbu8 = np.asarray(Xb).astype(np.uint8); self.Qu8 = {k: np.asarray(v).astype(np.uint8) for k, v in queries.items()}
        self.mu_b = {c: self.Xb[self.yb == c].mean(0) for c in self.base}
        self._c = {}

    def cache(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    def Qn(self, q):
        return self.cache(('Qn', q), lambda: nz(self.Q[q]))


class Sess:
    """One incremental state: seen classes; per seen new class its samples X (shots, then copies) and a cache key;
    items = all presented (x, y) of the incremental sessions so far, in presentation order (SLDA streaming)."""
    def __init__(self, seen, new, keys, items_X=None, items_y=None, skey=None):
        self.seen = [int(c) for c in seen]; self.new = new; self.keys = keys
        self.items_X = items_X; self.items_y = items_y; self.skey = skey


def class_means(ctx, sess):
    return {**{c: ctx.mu_b[c] for c in ctx.base}, **{c: sess.new[c].mean(0) for c in sess.new}}


# ------------------------------------------------------------------ heads
class NCM:
    name = 'ncm'

    def __init__(self, ctx):
        self.ctx = ctx

    def scores(self, sess):
        ctx = self.ctx; m = class_means(ctx, sess); P = nz(np.stack([m[c] for c in sess.seen]))
        return {q: full_scores(ctx.Qn(q) @ P.T, sess.seen, ctx.NC) for q in ctx.Q}


class CL2N:
    name = 'cl2n'

    def __init__(self, ctx):
        self.ctx = ctx; self.xbar = ctx.Xb.mean(0)
        T = nz(ctx.Xb - self.xbar); self.cb = {c: T[ctx.yb == c].mean(0) for c in ctx.base}
        self.TQ = {q: nz(ctx.Q[q] - self.xbar) for q in ctx.Q}

    def scores(self, sess):
        ctx = self.ctx; cen = {**self.cb, **{c: nz(sess.new[c] - self.xbar).mean(0) for c in sess.new}}
        P = np.stack([cen[c] for c in sess.seen])
        out = {}
        for q, T in self.TQ.items():
            d2 = (T * T).sum(1)[:, None] - 2 * T @ P.T + (P * P).sum(1)[None]
            out[q] = full_scores(-d2, sess.seen, ctx.NC)
        return out


class TEEN:
    name = 'teen'

    def __init__(self, ctx, alpha, tau):
        self.ctx = ctx; self.alpha = float(alpha); self.tau = float(tau)
        self.Pb = nz(np.stack([ctx.mu_b[c] for c in ctx.base]))

    def calibrate(self, cn):
        cur = nz(cn); s = self.tau * (self.Pb @ cur); w = np.exp(s - s.max()); w /= w.sum()
        delta = nz(w @ self.Pb)
        return (1 - self.alpha) * cur + self.alpha * delta

    def scores(self, sess):
        ctx = self.ctx; m = class_means(ctx, sess)
        P = nz(np.stack([self.calibrate(m[c]) if c in sess.new else m[c] for c in sess.seen]))
        return {q: full_scores(ctx.Qn(q) @ P.T, sess.seen, ctx.NC) for q in ctx.Q}


class BinProto:
    name = 'binproto'

    def __init__(self, ctx, W):
        self.ctx = ctx; self.W = int(W)

    def proto(self, m):
        B = np.zeros(len(m), np.uint8)
        if m.any():
            B[np.argsort(-m, kind='stable')[:self.W]] = 1
        return B

    def scores(self, sess):
        ctx = self.ctx; m = class_means(ctx, sess); B = np.stack([self.proto(m[c]) for c in sess.seen])
        return {q: full_scores(vc.potentials(ctx.Qu8[q], B.T), sess.seen, ctx.NC) for q in ctx.Q}


class NN1:
    name = 'nn1'

    def __init__(self, ctx):
        self.ctx = ctx; self.nb = {q: self._best(ctx.Qu8[q], ctx.Xbu8, ctx.yb, ctx.base) for q in ctx.Q}

    @staticmethod
    def _best(Q, R, yR, classes, chunk=4000):
        """(N, len(classes)) max over each class's exemplars of -Hamming (exact int via potentials)."""
        out = np.empty((len(Q), len(classes)), np.int32); nq = Q.sum(1, dtype=np.int64); nr = R.sum(1, dtype=np.int64)
        for i in range(0, len(Q), chunk):
            P = vc.potentials(Q[i:i + chunk], R.T).astype(np.int64)
            H = nq[i:i + chunk, None] + nr[None] - 2 * P
            for j, c in enumerate(classes):
                out[i:i + chunk, j] = -H[:, yR == c].min(1)
        return out

    def scores(self, sess):
        ctx = self.ctx; out = {}
        newc = [c for c in sess.seen if c in sess.new]
        for q in ctx.Q:
            Sb = dict(zip(ctx.base, self.nb[q].T))
            for c in newc:
                Xc = sess.new[c].astype(np.uint8)
                Sb[c] = self._best(ctx.Qu8[q], Xc, np.zeros(len(Xc), int), [0])[:, 0]
            out[q] = full_scores(np.stack([Sb[c] for c in sess.seen], 1), sess.seen, ctx.NC)
        return out


class SLDA:
    name = 'slda'

    def __init__(self, ctx, eps, streaming=True, base_state=None):
        from sklearn.covariance import OAS
        self.ctx = ctx; self.eps = float(eps); self.streaming = streaming
        if base_state is None:
            R = ctx.Xb - np.stack([ctx.mu_b[int(c)] for c in ctx.yb])
            base_state = dict(Sigma=OAS(assume_centered=True).fit(R).covariance_.astype(np.float64), n=len(ctx.Xb),
                              cnt={c: int((ctx.yb == c).sum()) for c in ctx.base})
        self.base_state = base_state

    def stream(self, X, y):
        """Official fit() order: covariance update with x - mu (mu before update; 0 for an unseen class), then mean
        update. S_t = t·Σ_t accumulates Δ_t = t/(t+1)·d dᵀ, so Σ_T = (t0 Σ0 + Σ_t Δ_t)/T (algebraically the loop)."""
        st = self.base_state; mu = {c: v.copy() for c, v in self.ctx.mu_b.items()}; cnt = dict(st['cnt'])
        t = st['n']; d_rows, a = [], []
        for x, c in zip(X, y):
            c = int(c); m = mu.get(c, np.zeros(self.ctx.D)); k = cnt.get(c, 0)
            d_rows.append(x - m); a.append(t / (t + 1.0))
            mu[c] = m + (x - m) / (k + 1); cnt[c] = k + 1; t += 1
        Sigma = st['Sigma']
        if self.streaming and len(d_rows):
            Dm = np.asarray(d_rows); Sigma = (st['n'] * Sigma + (Dm * np.asarray(a)[:, None]).T @ Dm) / t
        return mu, Sigma

    def scores(self, sess):
        from scipy.linalg import cho_factor, cho_solve
        ctx = self.ctx
        X = sess.items_X if sess.items_X is not None else np.zeros((0, ctx.D))
        y = sess.items_y if sess.items_y is not None else np.zeros(0, int)
        mu, Sigma = self.stream(X, y)
        M = np.stack([mu[c] for c in sess.seen]).T
        A = (1 - self.eps) * Sigma + self.eps * np.eye(ctx.D)
        Wl = cho_solve(cho_factor(A), M); b = 0.5 * (M * Wl).sum(0)
        return {q: full_scores(ctx.Q[q] @ Wl - b, sess.seen, ctx.NC) for q in ctx.Q}


def tukey(X, lam):
    return X if lam is None or lam == 1 else (np.log(X) if lam == 0 else np.power(X, lam))


class FeCAMClass:
    """One class's FeCAM metric (Eq. 7-10) via Σs = cI + U B Uᵀ, U = [Rᵀ/sqrt(n-1), 1], B = diag(1.., γ2 V2):
    Σ̂^-1 = S Σs^-1 S (S = diag sqrt(diag Σs)), Σs^-1 = (1/c)[I - U (cI + B UᵀU)^-1 B Uᵀ] (push-through identity)."""
    def __init__(self, X, gamma, lam):
        X = np.asarray(X, np.float64); n, D = X.shape
        self.lam = lam; self.mu_t = tukey(X.mean(0), lam); Xt = tukey(X, lam)
        self.identity = False
        if n < 2:
            self.identity = True; return
        R = Xt - Xt.mean(0); dS = (R * R).sum(0) / (n - 1); V1 = dS.mean()
        if V1 <= 0:
            self.identity = True; return
        rs = R.sum(1); V2 = ((rs @ rs) / (n - 1) - dS.sum()) / (D * (D - 1))
        c = gamma * V1 - gamma * V2
        if not c > 1e-12 * gamma * V1:
            raise FloatingPointError(f'FeCAM: c = {c} not positive (V1 {V1}, V2 {V2})')
        self.c = c; self.s = np.sqrt(dS + gamma * V1)
        self.U = np.concatenate([R.T / np.sqrt(n - 1), np.ones((D, 1))], 1)
        Bd = np.concatenate([np.ones(n), [gamma * V2]])
        self.Mid = np.linalg.solve(c * np.eye(n + 1) + Bd[:, None] * (self.U.T @ self.U), np.diag(Bd))

    def dist(self, Q, chunk=8000):
        out = np.empty(len(Q))
        for i in range(0, len(Q), chunk):
            Y = tukey(Q[i:i + chunk], self.lam) - self.mu_t
            if self.identity:
                out[i:i + chunk] = (Y * Y).sum(1); continue
            Y = Y * self.s; Z = Y @ self.U
            out[i:i + chunk] = ((Y * Y).sum(1) - ((Z @ self.Mid) * Z).sum(1)) / self.c
        return out


class FeCAM:
    name = 'fecam'

    def __init__(self, ctx, gamma, lam):
        self.ctx = ctx; self.gamma = float(gamma); self.lam = lam; self._new = {}
        cls = {c: FeCAMClass(ctx.Xb[ctx.yb == c], self.gamma, lam) for c in ctx.base}
        self.Db = {q: np.stack([cls[c].dist(ctx.Q[q]) for c in ctx.base], 1) for q in ctx.Q}
        self.n_identity_base = sum(m.identity for m in cls.values())

    def reset(self):
        self._new = {}

    def scores(self, sess):
        ctx = self.ctx; out = {}
        for c in sess.new:
            k = sess.keys[c]
            if k not in self._new:
                m = FeCAMClass(sess.new[c], self.gamma, self.lam)
                self._new[k] = (m.identity, {q: m.dist(ctx.Q[q]) for q in ctx.Q})
        for q in ctx.Q:
            Dd = dict(zip(ctx.base, self.Db[q].T))
            for c in sess.new:
                Dd[c] = self._new[sess.keys[c]][1][q]
            out[q] = full_scores(-np.stack([Dd[c] for c in sess.seen], 1), sess.seen, ctx.NC)
        return out


class Ridge:
    name = 'ridge'

    def __init__(self, ctx, lam):
        self.ctx = ctx; self.lam = float(lam)
        Gb, Bb, nbar = ctx.cache('ridge_base', lambda: (ctx.Xb.T @ ctx.Xb, ctx.Xb.T @ np.eye(ctx.NC)[ctx.yb],
                                                         len(ctx.Xb) / len(ctx.base)))
        self.Gb, self.Bb, self.nbar = Gb, Bb, nbar

    def scores(self, sess):
        from scipy.linalg import cho_factor, cho_solve
        ctx = self.ctx; G = self.Gb.copy(); B = self.Bb.copy()
        for c, X in sess.new.items():
            w = self.nbar / len(X); G += w * (X.T @ X); B[:, c] += w * X.sum(0)
        Wr = cho_solve(cho_factor(G + self.lam * np.eye(ctx.D)), B[:, sess.seen])
        return {q: full_scores(ctx.Q[q] @ Wr, sess.seen, ctx.NC) for q in ctx.Q}


class RanPAC:
    name = 'ranpac'

    def __init__(self, ctx, M, lam_grid, split):
        g = vc.stream('ranpac', ctx.seed)
        self.ctx = ctx; self.Wr = g.standard_normal((ctx.D, int(M)))
        self.Hb = self.H(ctx.Xb); nb = len(ctx.Xb)
        Yb = np.eye(ctx.NC)[ctx.yb][:, ctx.base]
        perm = g.permutation(nb); n80 = int(split * nb); i80, i20 = perm[:n80], perm[n80:]   # RanPAC App. C.1
        K80 = self.Hb[i80] @ self.Hb[i80].T; e, V = np.linalg.eigh(K80); e = np.maximum(e, 0)
        K2080 = self.Hb[i20] @ self.Hb[i80].T; VY = V.T @ Yb[i80]; KV = K2080 @ V
        self.mse = [float(np.mean((KV @ (VY / (e + lam)[:, None]) - Yb[i20]) ** 2)) for lam in lam_grid]
        self.lam = float(lam_grid[int(np.argmin(self.mse))])
        e2, self.V = np.linalg.eigh(self.Hb @ self.Hb.T); self.e = np.maximum(e2, 0)
        self.Kq = {q: self.H(ctx.Q[q]) @ self.Hb.T for q in ctx.Q}
        self.Hq = {q: self.H(ctx.Q[q]) for q in ctx.Q}

    def H(self, X, chunk=4000):
        return np.concatenate([np.maximum(X[i:i + chunk] @ self.Wr, 0) for i in range(0, len(X), chunk)]) if len(X) else np.zeros((0, self.Wr.shape[1]))

    def Ainv(self, B):
        return self.V @ ((self.V.T @ B) / (self.e + self.lam)[:, None])

    def scores(self, sess):
        """Dual ridge on [base; new]: block solve with the Schur complement of the cached base kernel."""
        ctx = self.ctx; seen = sess.seen; col = {c: i for i, c in enumerate(seen)}
        Yb = np.zeros((len(ctx.Xb), len(seen))); Yb[np.arange(len(ctx.yb)), [col[int(c)] for c in ctx.yb]] = 1
        newc = [c for c in seen if c in sess.new]
        AiYb = self.Ainv(Yb)
        if not newc:
            return {q: full_scores(self.Kq[q] @ AiYb, seen, ctx.NC) for q in ctx.Q}
        Xn = np.concatenate([sess.new[c] for c in newc]); Hn = self.H(Xn)
        Yn = np.zeros((len(Xn), len(seen))); r = 0
        for c in newc:
            Yn[r:r + len(sess.new[c]), col[c]] = 1; r += len(sess.new[c])
        Kbn = self.Hb @ Hn.T; AiKbn = self.Ainv(Kbn)
        Sch = Hn @ Hn.T + self.lam * np.eye(len(Xn)) - Kbn.T @ AiKbn
        an = np.linalg.solve(Sch, Yn - Kbn.T @ AiYb); ab = AiYb - AiKbn @ an
        return {q: full_scores(self.Kq[q] @ ab + (self.Hq[q] @ Hn.T) @ an, seen, ctx.NC) for q in ctx.Q}


class MultiProto:
    name = 'multiproto10'

    def __init__(self, ctx, k, base_keys):
        self.ctx = ctx; self.k = int(k); self._new = {}
        cen = {c: self.centres(ctx.Xb[ctx.yb == c], base_keys(c)) for c in ctx.base}
        self.Sb = {q: np.stack([(ctx.Qn(q) @ cen[c].T).max(1) for c in ctx.base], 1) for q in ctx.Q}

    def centres(self, X, key):
        from sklearn.cluster import KMeans
        U, first = np.unique(X, axis=0, return_index=True); U = X[np.sort(first)]
        if len(U) <= self.k:
            return nz(U)
        rs = int(vc.stream('multiproto', self.ctx.seed, *key).integers(2 ** 31 - 1))
        km = KMeans(n_clusters=self.k, init='k-means++', n_init=1, algorithm='lloyd', random_state=rs).fit(X)
        return nz(km.cluster_centers_)

    def reset(self):
        self._new = {}

    def scores(self, sess):
        ctx = self.ctx; out = {}
        for c in sess.new:
            k = sess.keys[c]
            if k not in self._new:
                P = self.centres(sess.new[c], k)
                self._new[k] = {q: (ctx.Qn(q) @ P.T).max(1) for q in ctx.Q}
        for q in ctx.Q:
            Sd = dict(zip(ctx.base, self.Sb[q].T))
            for c in sess.new:
                Sd[c] = self._new[sess.keys[c]][q]
            out[q] = full_scores(np.stack([Sd[c] for c in sess.seen], 1), sess.seen, ctx.NC)
        return out


class LogReg:
    name = 'logreg'

    def __init__(self, ctx, Cval):
        self.ctx = ctx; self.C = float(Cval); self.last = None

    def scores(self, sess):
        from sklearn.linear_model import LogisticRegression
        ctx = self.ctx; newc = [c for c in sess.seen if c in sess.new]
        X = np.concatenate([ctx.Xb] + [sess.new[c] for c in newc])
        y = np.concatenate([ctx.yb] + [np.full(len(sess.new[c]), c) for c in newc])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            lr = LogisticRegression(C=self.C, solver='lbfgs', max_iter=LOGREG_MAX_ITER, class_weight='balanced').fit(X, y)
        assert list(lr.classes_) == sorted(sess.seen)
        self.last = dict(n_iter=int(np.max(lr.n_iter_)), conv_warning=any('converge' in str(x.message).lower() for x in w))
        pos = [list(lr.classes_).index(c) for c in sess.seen]
        return {q: full_scores(lr.decision_function(ctx.Q[q])[:, pos], sess.seen, ctx.NC) for q in ctx.Q}


# ------------------------------------------------------------------ tuning (D-TUNE)
def base_val_choice(ctx_full, yva, head, grid):
    """Protocol-draft default rule for ridge / logreg: closed-set accuracy on base validation (exact ties), base fit
    only, ties -> first in ascending grid order."""
    crit = []
    for v in grid:
        h = Ridge(ctx_full, v) if head == 'ridge' else LogReg(ctx_full, v)
        S = h.scores(Sess(ctx_full.base, {}, {}))['val']
        crit.append(vc.evaluate(S, yva, ctx_full.base, ctx_full.base, [], per_class=False)['all']['exp'])
    return grid[choose(grid, crit)], crit


def tune(feat, out_dir, cont=None, argv=None):
    t0 = time.perf_counter()
    meta = json.load(open(feat[:-4] + '.json')); seed = meta['seed']; NB = meta['n_base']
    Z = KeyGuard(feat, TUNE_KEYS)
    Ftr, ytr, tr_az, Fva, yva = (Z[k] for k in ('Ftr', 'ytr', 'tr_az', 'Fva', 'yva'))
    assert ytr.max() < NB and yva.max() < NB and set(np.unique(ytr)) == set(range(NB)), 'non-base rows in Ftr/Fva'
    pn = sorted(int(c) for c in vc.stream('pseudo', seed).choice(NB, N_PSEUDO_NEW, replace=False))
    pb = [c for c in range(NB) if c not in pn]
    lab = np.empty(NB, int); lab[pb] = np.arange(len(pb)); lab[pn] = len(pb) + np.arange(len(pn))
    PB, PN = list(range(len(pb))), list(range(len(pb), NB))
    rb = np.where(np.isin(ytr, pb))[0]; rn = np.where(np.isin(ytr, pn))[0]
    ynp_p = lab[ytr[rn]] - len(pb); yq = lab[yva]
    shots = []
    for p in range(N_PSEUDO_REPS):
        sh = vc.shots_acq(ynp_p, tr_az[rn], seed, PSEUDO_REP0 + p, K_PSEUDO)
        shots.append({len(pb) + c: [int(rn[i]) for i in v] for c, v in sh.items()})   # Ftr row indices
    used_rows = sorted(set(rb.tolist()) | {i for s in shots for v in s.values() for i in v})
    assert set(used_rows) <= set(range(len(Ftr))) and np.all(ytr[used_rows] < NB)

    def sessions(Fsrc):
        out = []
        for p, sh in enumerate(shots):
            new = {c: np.asarray(Fsrc[v], np.float64) for c, v in sh.items()}
            idx = np.concatenate([sh[c] for c in PN])
            items = vc.presentation(idx, False, vc.stream('pseudo', seed, 1, p), C['N_COPIES'])
            iX = np.asarray(Fsrc[[i for i, _ in items]], np.float64); iy = lab[ytr[[i for i, _ in items]]]
            out.append(Sess(PB + PN, new, {c: ('pseudo', p, c) for c in PN}, iX, iy))
        return out

    def crit_of(make, ctx, sl):
        h = make(ctx); v = []
        for s in sl:
            if hasattr(h, 'reset'):
                h.reset()
            S = h.scores(s)['val']
            v.append(vc.evaluate(S, yq, PB + PN, PB, PN, per_class=False)['HA']['exp'])
        return float(np.mean(v)), v

    ctx = Ctx(Ftr[rb], lab[ytr[rb]], PB, NB, {'val': Fva}, binary=True, seed=seed)
    ctx_full = Ctx(Ftr, ytr, list(range(NB)), NB, {'val': Fva}, binary=True, seed=seed)
    sl = sessions(Ftr)
    res = {}
    defaults = {'teen': (LIT['teen']['alpha'], LIT['teen']['tau']), 'slda': LIT['slda']['eps'],
                'fecam': LIT['fecam']['gamma'], 'fecam_cont': LIT['fecam']['gamma']}
    for head in ('ridge', 'logreg'):
        d, crit = base_val_choice(ctx_full, yva, head, GRIDS[head])
        defaults[head] = d; res[f'{head}_default_rule'] = dict(grid=GRIDS[head], base_val_closed_set_exp=crit, chosen=d)
    makers = {
        'teen': lambda v: (lambda c: TEEN(c, *v)), 'slda': lambda v: (lambda c: SLDA(c, v, True)),
        'fecam': lambda v: (lambda c: FeCAM(c, v, LIT['fecam']['tukey'])), 'ridge': lambda v: (lambda c: Ridge(c, v)),
        'logreg': lambda v: (lambda c: LogReg(c, v))}
    for head in ('teen', 'slda', 'fecam', 'ridge', 'logreg'):
        grid = [defaults[head]] + [v for v in GRIDS[head] if v != defaults[head]]
        assert grid[0] == defaults[head] and len(set(map(str, grid))) == len(grid)
        cs = [crit_of(makers[head](v), ctx, sl) for v in grid]
        i = choose(grid, [c[0] for c in cs])
        res[head] = dict(grid=grid, pseudo_HA=[c[0] for c in cs], pseudo_HA_per_rep=[c[1] for c in cs],
                         chosen=grid[i], default=defaults[head], chosen_is_default=bool(i == 0))
    keys_cont = None
    if cont is not None:
        Zc = KeyGuard(cont, TUNE_KEYS_CONT); Ctr, Cva = Zc['Ctr'].astype(np.float64), Zc['Cva'].astype(np.float64)
        assert len(Ctr) == len(Ftr) and len(Cva) == len(Fva)
        lam_c = LIT['fecam']['tukey'] if Ctr.min() >= 0 else None
        cctx = Ctx(Ctr[rb], lab[ytr[rb]], PB, NB, {'val': Cva}, binary=False, seed=seed)
        slc = sessions(Ctr); grid = GRIDS['fecam_cont']
        cs = [crit_of(lambda c, v=v: FeCAM(c, v, lam_c), cctx, slc) for v in grid]
        i = choose(grid, [c[0] for c in cs])
        res['fecam_cont'] = dict(grid=grid, pseudo_HA=[c[0] for c in cs], pseudo_HA_per_rep=[c[1] for c in cs],
                                 chosen=grid[i], default=defaults['fecam_cont'], chosen_is_default=bool(i == 0),
                                 tukey=lam_c)
        keys_cont = sorted(Zc.read)
    assert Z.read <= TUNE_KEYS
    out = dict(fold=meta.get('fold'), seed=seed, kind='host_tuning', features=os.path.relpath(os.path.abspath(feat), vc.REPO),
               features_meta_sha=meta.get('sha'), pseudo_new_base_idx=pn, pseudo_base_idx=pb, K=K_PSEUDO,
               n_pseudo_reps=N_PSEUDO_REPS, pseudo_shot_rep0=PSEUDO_REP0, criterion='pseudo-HA (exact tie credit), mean of reps',
               shot_type='plain (base rows have no shifted copies)', queries='Fva rows, all 35 base types',
               rows_read=dict(Ftr_pseudo_base=vc.sha_array(rb), n_Ftr_pseudo_base=int(len(rb)),
                              Ftr_shots=[{str(c): v for c, v in s.items()} for s in shots],
                              Fva=int(len(Fva)), Ftr_rows_used_sha=vc.sha_array(np.array(used_rows))),
               keys_read=sorted(Z.read), keys_read_cont=keys_cont, heads=res,
               chosen={h: res[h]['chosen'] for h in TUNED if h in res},
               defaults={h: defaults[h] for h in TUNED})
    path = f'{out_dir}/host_tuning.json'
    vc.atomic_json(path, out)
    vc.write_meta(path, __file__, argv or sys.argv, time.perf_counter() - t0)
    return out


# ------------------------------------------------------------------ main run
def build_heads(ctxb, ctxc, meta, tun, aug, shot_mode, timing):
    """Readout name -> head instance; a '_default' readout shares the instance when the chosen value is the default."""
    seed = meta['seed']; heads = {}; t = time.perf_counter

    def add(name, fn):
        t0 = t(); heads[name] = fn(); timing[f'init_{name}'] = t() - t0

    ch, df = tun['chosen'], tun['defaults']
    add('ncm', lambda: NCM(ctxb)); add('cl2n', lambda: CL2N(ctxb))
    add('teen', lambda: TEEN(ctxb, *ch['teen']))
    add('teen_default', lambda: heads['teen'] if tuple(ch['teen']) == tuple(df['teen']) else TEEN(ctxb, *df['teen']))
    add('binproto', lambda: BinProto(ctxb, meta['W_vendor']))
    add('slda', lambda: SLDA(ctxb, ch['slda'], True))
    add('slda_default', lambda: heads['slda'] if ch['slda'] == df['slda'] else SLDA(ctxb, df['slda'], True, heads['slda'].base_state))
    add('slda_frozen', lambda: SLDA(ctxb, ch['slda'], False, heads['slda'].base_state))
    add('fecam', lambda: FeCAM(ctxb, ch['fecam'], LIT['fecam']['tukey']))
    add('fecam_default', lambda: heads['fecam'] if ch['fecam'] == df['fecam'] else FeCAM(ctxb, df['fecam'], LIT['fecam']['tukey']))
    add('ridge', lambda: Ridge(ctxb, ch['ridge']))
    add('ridge_default', lambda: heads['ridge'] if ch['ridge'] == df['ridge'] else Ridge(ctxb, df['ridge']))
    add('ranpac', lambda: RanPAC(ctxb, LIT['ranpac']['M'], LIT['ranpac']['lam_grid'], LIT['ranpac']['split']))
    add('multiproto10', lambda: MultiProto(ctxb, LIT['multiproto10']['k'], lambda c: (0, c)))
    add('logreg', lambda: LogReg(ctxb, ch['logreg']))
    add('logreg_default', lambda: heads['logreg'] if ch['logreg'] == df['logreg'] else LogReg(ctxb, df['logreg']))
    add('nn1', lambda: NN1(ctxb))
    if ctxc is not None:
        lam_c = tun['heads']['fecam_cont']['tukey']
        assert lam_c == (LIT['fecam']['tukey'] if ctxc.Xb.min() >= 0 else None)
        add('ncm_cont', lambda: NCM(ctxc))
        add('fecam_cont', lambda: FeCAM(ctxc, ch['fecam_cont'], lam_c))
        add('fecam_cont_default', lambda: heads['fecam_cont'] if ch['fecam_cont'] == df['fecam_cont'] else FeCAM(ctxc, df['fecam_cont'], lam_c))
    return heads


def limit_threads(n):
    """threadpoolctl only limits libraries already loaded: load scipy's and sklearn's BLAS/OpenMP first, then limit,
    then assert every pool is at n (c1 §6: host heads capped beside chip work)."""
    import scipy.linalg, sklearn.linear_model, sklearn.cluster, sklearn.covariance   # noqa: F401 (load the libraries)
    from threadpoolctl import threadpool_limits, threadpool_info
    threadpool_limits(n)
    info = threadpool_info()
    assert info and all(d['num_threads'] == n for d in info), info
    return [(d['internal_api'], d['num_threads']) for d in info]


def parse_cases(s):
    return [(int(c[:-1]), 'step' if c[-1] == 's' else 'seq') for c in s.split(',')]


def eval_all(heads, sess_b, sess_c, ys, NB, NEW, timing):
    """Per readout: {test set: evaluate-dict}, plus the float32 score matrices. Shared instances are scored once."""
    ev, S_keep, done = {}, {}, {}
    for name, h in heads.items():
        if id(h) not in done:
            t0 = time.perf_counter()
            done[id(h)] = h.scores(sess_c if name.endswith('_cont') or name.endswith('_cont_default') else sess_b)
            timing[name] = timing.get(name, 0.0) + time.perf_counter() - t0
        S = done[id(h)]; S_keep[name] = S
        ev[name] = {q: vc.evaluate(S[q], ys[q], sess_b.seen, list(range(NB)), NEW) for q in S}
    return ev, S_keep


def run_rep(Z, Zc, meta, heads, rep, cases, aug, shot_mode, sess0_ev, save_K):
    NB, NN = meta['n_base'], meta['n_new']; NC = NB + NN; seed = meta['seed']
    BASE, NEW = list(range(NB)), list(range(NB, NC))
    Fnp, ynp, pool_az = Z['Fnp'], Z['ynp'], Z['pool_az']; D = Fnp.shape[1]
    ys = {'test30': Z['yte'], 'test45': Z['yte45']}
    for h in heads.values():
        if hasattr(h, 'reset'):
            h.reset()
    rows, scores, timing = [], {}, {}
    for K, mode in cases:
        sh = {c + NB: v for c, v in vc.shots(ynp, pool_az, seed, rep, K, shot_mode).items()}
        sessions = vc.sessions_for(mode, seed, rep, NEW)

        def samples(F, Faug, c):
            X = F[sh[c]].astype(np.float64)
            return np.concatenate([X, Faug[sh[c]].reshape(-1, F.shape[1]).astype(np.float64)]) if aug else X
        keys = {c: (rep, K, SHOT_CODE[shot_mode], int(aug), c) for c in NEW}
        seen = list(BASE); sess_out = [{'seen': list(BASE), **sess0_ev}]; iX, iy = [], []; extra = []
        for si, scls in enumerate(sessions, 1):
            seen = seen + list(scls)
            idx = np.concatenate([sh[c] for c in scls])
            items = vc.presentation(idx, aug, vc.present_stream(seed, rep, K, mode, si), C['N_COPIES'])
            iX += [Fnp[i] if j < 0 else Z['Fnp_aug'][i, j] for i, j in items]; iy += [NB + int(ynp[i]) for i, _ in items]
            newc = [c for c in seen if c >= NB]
            sb = Sess(seen, {c: samples(Fnp, Z['Fnp_aug'], c) for c in newc}, keys,
                      np.asarray(iX, np.float64), np.asarray(iy), skey=(K, mode, si))
            sc = Sess(seen, {c: samples(Zc['Cnp'], Zc['Cnp_aug'], c) for c in newc}, keys) if Zc is not None else None
            ev, S = eval_all(heads, sb, sc, ys, NB, NEW, timing)
            sess_out.append({'seen': list(seen), 'test30': {n: e['test30'] for n, e in ev.items()},
                             'test45': {n: e['test45'] for n, e in ev.items()}})
            extra.append({n: dict(heads[n].last) for n in ('logreg', 'logreg_default') if heads[n].last is not None})
            if si == len(sessions) and mode == 'step' and K in save_K:
                for n, Sq in S.items():
                    scores[f'{n}__r{rep}_K{K}_{shot_mode}'] = Sq['test30']
        rows.append(dict(rep=rep, K=K, mode=mode, shot_mode=shot_mode, aug=bool(aug),
                         order=[s[0] for s in sessions] if mode == 'seq' else None,
                         shots={str(c): [int(i) for i in v] for c, v in sh.items()},
                         sessions=sess_out, logreg_fit=extra))
    return rows, scores, timing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('features'); ap.add_argument('--out-dir', required=True)
    ap.add_argument('--tune', action='store_true', help='D-TUNE on base data only; writes host_tuning.json')
    ap.add_argument('--continuous', default=None, help='c_cont.npz (default: next to the features)')
    ap.add_argument('--no-continuous', action='store_true', help='tests only: skip ncm_cont / fecam_cont')
    ap.add_argument('--aug-shots', action='store_true'); ap.add_argument('--shot-mode', default='acq', choices=vc.SHOT_MODES)
    ap.add_argument('--repeats', type=int, default=None, help='default 30 (acq) / 10 (file)')
    ap.add_argument('--cases', default='1s,5s,10s,5q'); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--tuning', default=None, help='host_tuning.json (default: OUT_DIR/host_tuning.json)')
    ap.add_argument('--stop-after', type=int, default=None, help='tests only: exit 0 after this many new repeats')
    ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv)
    pools = limit_threads(A.threads)
    if A.require_freeze:
        vc.verify_freeze(script=__file__)
    cont = None if A.no_continuous else (A.continuous or os.path.join(os.path.dirname(A.features), 'c_cont.npz'))
    if cont is not None and not os.path.exists(cont):
        raise FileNotFoundError(f'continuous features {cont} missing (use --no-continuous only in tests)')
    os.makedirs(A.out_dir, exist_ok=True)
    if A.tune:
        tune(A.features, A.out_dir, cont, argv)
        print(f'[host] tuning written {A.out_dir}/host_tuning.json', flush=True); return 0
    t_start = time.perf_counter()
    tpath = A.tuning or f'{A.out_dir}/host_tuning.json'
    tun = json.load(open(tpath)); meta = json.load(open(A.features[:-4] + '.json'))
    assert tun['seed'] == meta['seed'] and tun['features_meta_sha'] == meta.get('sha'), 'tuning file from other features'
    assert (cont is None) == (tun['keys_read_cont'] is None), 'tuning and run disagree on continuous heads'
    assert meta['n_base'] == C['N_BASE'] and meta['n_new'] == C['N_NEW'], meta
    R = A.repeats if A.repeats is not None else (C['R_PRIMARY'] if A.shot_mode == 'acq' else C['R_OTHER'])
    tag = f"host_{'aug' if A.aug_shots else 'plain'}{'_file' if A.shot_mode == 'file' else ''}"
    Z = dict(np.load(A.features)); Zc = dict(np.load(cont)) if cont else None
    NB, NN = meta['n_base'], meta['n_new']; NC = NB + NN; BASE, NEW = list(range(NB)), list(range(NB, NC))
    for k in ('Ftr', 'Fnp', 'Fte', 'Fte45'):
        assert Z[k].dtype == np.uint8 and Z[k].max() <= 1, k
    queries = {'test30': Z['Fte'], 'test45': Z['Fte45']}
    init_t = {}
    ctxb = Ctx(Z['Ftr'], Z['ytr'], BASE, NC, queries, binary=True, seed=meta['seed'])
    ctxc = Ctx(Zc['Ctr'], Z['ytr'], BASE, NC, {'test30': Zc['Cte'], 'test45': Zc['Cte45']}, binary=False,
               seed=meta['seed']) if Zc is not None else None
    heads = build_heads(ctxb, ctxc, meta, tun, A.aug_shots, A.shot_mode, init_t)
    s0b = Sess(BASE, {}, {}, None, None); s0c = Sess(BASE, {}, {}) if ctxc else None
    ev0, _ = eval_all(heads, s0b, s0c, {'test30': Z['yte'], 'test45': Z['yte45']}, NB, NEW, init_t)
    sess0_ev = {'test30': {n: e['test30'] for n, e in ev0.items()}, 'test45': {n: e['test45'] for n, e in ev0.items()}}
    ck = f'{A.out_dir}/ckpt'; os.makedirs(ck, exist_ok=True)
    cases = parse_cases(A.cases); done_new = 0
    for rep in range(R):
        base = f'{ck}/{tag}.r{rep}'
        if all(vc.validate_output(base + s) for s in ('.json', '_s.npz', '_t.json')):
            continue
        t0 = time.perf_counter()
        rows, scores, timing = run_rep(Z, Zc, meta, heads, rep, cases, A.aug_shots, A.shot_mode, sess0_ev, (5, 10))
        timing['rep_s'] = time.perf_counter() - t0
        vc.atomic_npz(base + '_s.npz', **scores); vc.atomic_json(base + '_t.json', timing); vc.atomic_json(base + '.json', rows)
        print(f'[{tag}] rep {rep + 1}/{R} done', flush=True)
        done_new += 1
        if A.stop_after is not None and done_new >= A.stop_after:
            return 0
    runs, S_all, T_all = [], {}, []
    for rep in range(R):
        base = f'{ck}/{tag}.r{rep}'
        runs += json.load(open(base + '.json')); T_all.append(json.load(open(base + '_t.json')))
        S_all.update(dict(np.load(base + '_s.npz')))
    rp = heads['ranpac']
    hp = {'teen': dict(alpha=heads['teen'].alpha, tau=heads['teen'].tau),
          'teen_default': dict(alpha=heads['teen_default'].alpha, tau=heads['teen_default'].tau),
          'slda': dict(eps=heads['slda'].eps, covariance='streaming (plastic), OAS base'),
          'slda_default': dict(eps=heads['slda_default'].eps), 'slda_frozen': dict(eps=heads['slda_frozen'].eps),
          'fecam': dict(gamma1=heads['fecam'].gamma, gamma2=heads['fecam'].gamma, tukey=LIT['fecam']['tukey']),
          'fecam_default': dict(gamma1=heads['fecam_default'].gamma, gamma2=heads['fecam_default'].gamma),
          'ridge': dict(lam=heads['ridge'].lam), 'ridge_default': dict(lam=heads['ridge_default'].lam),
          'ranpac': dict(M=LIT['ranpac']['M'], lam=rp.lam, lam_grid=LIT['ranpac']['lam_grid'], split_mse=rp.mse),
          'multiproto10': dict(k=LIT['multiproto10']['k']), 'binproto': dict(W=int(meta['W_vendor'])),
          'logreg': dict(C=heads['logreg'].C, solver='lbfgs', class_weight='balanced', max_iter=LOGREG_MAX_ITER,
                         label='joint/exemplar reference'),
          'logreg_default': dict(C=heads['logreg_default'].C), 'nn1': dict(label='exemplar reference')}
    if ctxc is not None:
        hp['fecam_cont'] = dict(gamma1=heads['fecam_cont'].gamma, tukey=heads['fecam_cont'].lam)
        hp['fecam_cont_default'] = dict(gamma1=heads['fecam_cont_default'].gamma)
    res = dict(arm=tag, fold=meta.get('fold'), kind='host',
               config=dict(aug=bool(A.aug_shots), shot_mode=A.shot_mode, R=R, cases=A.cases, readouts=list(heads),
                           heads=hp, primary='ncm', named_slda='slda (streaming covariance)',
                           tuning_sha=vc.sha256_file(tpath), features=os.path.relpath(os.path.abspath(A.features), vc.REPO),
                           features_meta_sha=meta.get('sha'),
                           continuous=os.path.relpath(os.path.abspath(cont), vc.REPO) if cont else None,
                           fecam_identity_base_classes=heads['fecam'].n_identity_base),
               runs=runs)
    out = f'{A.out_dir}/{tag}.json'
    vc.atomic_npz(f'{A.out_dir}/{tag}_scores.npz', **S_all)
    vc.atomic_json(f'{A.out_dir}/{tag}_timing.json', dict(init=init_t, reps=T_all))
    vc.atomic_json(out, res)
    vc.write_meta(out, __file__, sys.argv if argv is None else argv, time.perf_counter() - t_start, extra=dict(threads=A.threads, thread_pools=pools))
    print(f'[{tag}] written {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
