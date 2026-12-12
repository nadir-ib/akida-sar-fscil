"""V7 common module (FROZEN_PROTOCOL_V7; arena/synthesis/FINAL_PLAN.md = c1 PLAN §4.1 + amendments A1-A18).
Every V7 script imports its constants, random streams, data draws, scoring, statistics and I/O from here.
No V6 file is edited; the V6 rules that V7 keeps (file-random shots, 5q order, groups) are reimplemented and
checked byte-for-byte against novel_data.py / atrnet_pipeline_v6.py by the unit tests (exp/v7_tests).
This module never prints an accuracy."""
import os, sys, json, math, hashlib, tempfile, fcntl, re
import numpy as np

# ------------------------------------------------------------------ constants (A7: compared with the frozen protocol)
REPO = '/home/umut/DEV/Radar-Classification'
DATA_ROOT = f'{REPO}/data_atrnet/extracted'
EOC = 'EOC_depression'
RUNS = f'{REPO}/runs_v7'
PREREG = f'{REPO}/docs/paper/evidence/v7_prereg'
PROTOCOL = f'{REPO}/docs/paper/FROZEN_PROTOCOL_V7.md'
FREEZE_FILE = f'{PREREG}/FREEZE_V7.sha256'
DEVIATIONS = f'{REPO}/docs/paper/DEVIATIONS_V7.md'
VENDOR_H5 = os.path.expanduser('~/.keras/models/akidanet_imagenet_224_alpha_50_edge_iq8_wq4_aq4.h5')

CONST = dict(
    N_TYPES=40, N_FOLDS=8, N_BASE=35, N_NEW=5, GROUP_SEED=2027, CLASS_DRAW_SEED=[2027, 7],
    VAL_MIN_FRAC_AZ=0.20, VAL_MIN_FILES=40, N_VAL=40, N_TRAIN=160, N_POOL=200, N_TEST30=400, N_TEST45=400,
    POOL_MIN_AZ=10, AZ_GRID=5, GUARD_DEG=5, SHOT_MIN_GAP_DEG=10, N_COPIES=4, SHIFT_PX=8, FT_SHIFT_COPIES=2,
    KS=[1, 5, 10], PRIMARY_K=5, R_PRIMARY=30, R_OTHER=10, CHANCE=2.5, RHO0=0.125, R0=0.80, LEVEL=0.95,
    S5A_MIN=7.5, ALPHA_S5B=0.025, LC=0.1, NPC_F=10, W_C10=30, VENDOR_W_FACTOR=1.2,
    CEIL_GRID=[0.125, 0.25, 0.5, 0.75, 1.0], OCC_TARGET=0.17, OCC_PER_CLASS=50,
    HOLM_M=4, ALPHA_HOLM=0.05, TOST_DELTA=2.0, HWSW_BAND=0.90, RHO_GRID=[0.0, 0.05, 0.10, 0.125, 0.20, 0.30],
    ROBUST_RHO_MAX=0.20, IMPRECISE_HALF_WIDTH=0.30, BOOT_B=20000, N_CHIP_CHECK=1000, SEED_BASE=20270,
    OPT_DEFAULTS=dict(initial_plasticity=1.0, min_plasticity=float(np.float32(0.1)), plasticity_decay=0.25),
    FT=dict(lr=1e-4, batch=32, max_epochs=100, patience=10, seed=0),
    RANPAC_M=10000, MULTIPROTO_K=10, MAX_SCORE=2048, JOINT_SEED=20370, CPU_AFFINITY='0-3,6-31')
C = CONST
MODE_CODE = {'step': 0, 'seq': 1}
SHOT_MODES = ('acq', 'file')
STREAM = dict(shots=6006, order=6007, base_order=7, present=7001, init=9009, init_alt=9010, copies=8808,
              pseudo=5050, occ=4040, ranpac=3030, multiproto=3131, chipcheck=2020,
              fittime_init=9999, fittime_sel=9998)
BOOT_SEED = [2027, 4242]


def fold_seed(f):
    return C['SEED_BASE'] + int(f)                      # V6 convention: 2027*10 + fold


# ------------------------------------------------------------------ random streams (c1 R4: no stream is shared)
def stream(name, seed, *ix):
    """Named generator. Every random choice of V7 comes from exactly one of these; evaluation consumes none."""
    if name not in STREAM:
        raise KeyError(name)
    return np.random.default_rng([int(seed), STREAM[name]] + [int(i) for i in ix])


def init_stream(seed, rep, K, mode, alt=False):
    return stream('init_alt' if alt else 'init', seed, rep, K, MODE_CODE[mode])


def present_stream(seed, rep, K, mode, sess):
    return stream('present', seed, rep, K, MODE_CODE[mode], sess)


# ------------------------------------------------------------------ names and azimuths
NAME_RE = re.compile(r'^([A-Z]+)_([A-Z]{2})_(\d+)_(\d+)_(\d+)\.tif$')


def parse_name(f):
    """'KU_HH_15_110_249295.tif' -> ('KU', 'HH', 15, 110, '249295')."""
    m = NAME_RE.match(os.path.basename(f))
    if not m:
        raise ValueError(f'unexpected file name {f}')
    b, p, dep, az, i = m.groups()
    return b, p, int(dep), int(az), i


def circ(a, b):
    d = abs(int(a) - int(b)) % 360
    return min(d, 360 - d)


def list_tifs(root, split, cls):
    return sorted(f for f in os.listdir(f'{root}/{EOC}/{split}/{cls}') if f.endswith('.tif'))


def groups(root=DATA_ROOT):
    """V6 groups: 40 types common to SOC_40 (train, test) and EOC (train, test_30), sorted, permuted by rng(2027), 8 x 5."""
    soc = set(os.listdir(f'{root}/SOC_40classes/train')) & set(os.listdir(f'{root}/SOC_40classes/test'))
    eoc = set(os.listdir(f'{root}/{EOC}/train')) & set(os.listdir(f'{root}/{EOC}/test_30'))
    cls = sorted(soc & eoc)
    assert len(cls) == C['N_TYPES'], len(cls)
    perm = np.random.default_rng(C['GROUP_SEED']).permutation(C['N_TYPES'])
    cls = [cls[i] for i in perm]
    return [cls[i * 5:(i + 1) * 5] for i in range(C['N_FOLDS'])]


def fold_roles(f, G):
    """(base types sorted by the sorted 40-type order, new types = G_f in group order)."""
    new = list(G[f]); allt = sorted(sum(G, []))
    base = [c for c in allt if c not in new]
    assert len(base) == C['N_BASE'] and len(new) == C['N_NEW']
    return base, new


def draw_class(idx, train_names, t30_names, t45_names):
    """Fixed per-class draws, independent of fold (D-3..D-7, D-13a). Names only; no image is opened.
    One generator rng([2027, 7, idx]) is consumed in a fixed order: band start, val, train, pool, test_30, test_45."""
    g = np.random.default_rng(C['CLASS_DRAW_SEED'] + [int(idx)])
    tr = sorted(train_names); az = np.array([parse_name(f)[3] for f in tr])
    assert all(parse_name(f)[2] == 15 for f in tr), 'train file not at 15 deg'
    assert np.all(az % C['AZ_GRID'] == 0), 'azimuth off the 5-degree grid'
    A = np.array(sorted(set(az.tolist()))); m = len(A)
    cnt = np.array([(az == a).sum() for a in A])
    s = int(g.integers(m)); k = -(-m // 5)                  # exact ceil(0.20 m)
    while cnt[[(s + j) % m for j in range(k)]].sum() < C['VAL_MIN_FILES'] and k < m:
        k += 1
    band = sorted(int(A[(s + j) % m]) for j in range(k))
    guard = sorted(int(a) for a in A if int(a) not in band and min(circ(a, b) for b in band) <= C['GUARD_DEG'])
    in_band = np.isin(az, band); in_guard = np.isin(az, guard)
    band_idx = np.where(in_band)[0]; out_idx = np.where(~in_band & ~in_guard)[0]
    assert len(band_idx) >= C['VAL_MIN_FILES'] and 5 * k >= m and C['VAL_MIN_FRAC_AZ'] == 0.20
    assert len(out_idx) >= C['N_TRAIN'], f'only {len(out_idx)} training files outside band and guard'
    val = [tr[i] for i in g.choice(band_idx, C['N_VAL'], replace=False)]
    train = [tr[i] for i in g.choice(out_idx, C['N_TRAIN'], replace=False)]
    pool = [tr[i] for i in g.choice(len(tr), C['N_POOL'], replace=False)]
    pool_az = [parse_name(f)[3] for f in pool]
    assert len(set(pool_az)) >= C['POOL_MIN_AZ'], 'pool covers fewer than 10 distinct azimuths'
    t30, t45 = sorted(t30_names), sorted(t45_names)
    assert all(parse_name(f)[2] == 30 for f in t30) and all(parse_name(f)[2] == 45 for f in t45)
    test30 = [t30[i] for i in g.choice(len(t30), C['N_TEST30'], replace=False)]
    test45 = [t45[i] for i in g.choice(len(t45), C['N_TEST45'], replace=False)]
    tr_az = {parse_name(f)[3] for f in train}
    assert not (tr_az & set(band)) and not (tr_az & set(guard)), 'training azimuth inside band or guard'
    assert {parse_name(f)[3] for f in val} <= set(band)
    return dict(idx=int(idx), band_az=band, guard_az=guard, n_distinct_az=int(m), val=val, train=train,
                pool=pool, pool_az=pool_az, test30=test30, test45=test45)


# ------------------------------------------------------------------ shots and orders
def shots_file(ynp, seed, rep, K):
    """V6 rule (novel_data.shots), byte-identical: file-random shots."""
    rng = stream('shots', seed, rep, K)
    return {int(c): rng.choice(np.where(ynp == c)[0], K, replace=False).tolist() for c in sorted(set(ynp.tolist()))}


def shots_acq(ynp, pool_az, seed, rep, K):
    """D-13: K shots per class from K distinct azimuths pairwise >= 10 deg apart (greedy over a random permutation of
    the class's distinct pool azimuths), then one file uniformly per accepted azimuth. No fallback: fewer than K raises."""
    rng = stream('shots', seed, rep, K); pool_az = np.asarray(pool_az); out = {}
    for c in sorted(set(ynp.tolist())):
        ic = np.where(ynp == c)[0]; azs = np.array(sorted(set(pool_az[ic].tolist())))
        acc = []
        for a in azs[rng.permutation(len(azs))]:
            if all(circ(a, b) >= C['SHOT_MIN_GAP_DEG'] for b in acc):
                acc.append(int(a))
            if len(acc) == K:
                break
        if len(acc) < K:
            raise RuntimeError(f'class {c}: only {len(acc)} azimuths >= {C["SHOT_MIN_GAP_DEG"]} deg apart for K={K}')
        out[int(c)] = [int(rng.choice(ic[pool_az[ic] == a])) for a in acc]
    return out


def shots(ynp, pool_az, seed, rep, K, shot_mode):
    return shots_acq(ynp, pool_az, seed, rep, K) if shot_mode == 'acq' else shots_file(ynp, seed, rep, K)


def seq_order(seed, rep, n=5):
    """V6 rule (novel_data.seq_order)."""
    return stream('order', seed, rep).permutation(n).tolist()


def sessions_for(mode, seed, rep, new_cls):
    if mode == 'step':
        return [list(new_cls)]
    return [[new_cls[i]] for i in seq_order(seed, rep, len(new_cls))]


def base_order(seed, rep, n):
    return stream('base_order', seed, rep).permutation(n)


def presentation(idx, aug, gen, n_copies):
    """Order in which a session's shots (and their copies) are presented. idx: pool indices (concatenated over classes).
    Returns (pool index, copy index) pairs; copy -1 = the original image. Same rule for chip and software arms."""
    idx = np.asarray(idx)[gen.permutation(len(idx))]
    items = [(int(i), -1) for i in idx]
    if aug:
        items += [(int(i), j) for i in idx for j in range(n_copies)]
        items = [items[o] for o in gen.permutation(len(items))]
    return items


# ------------------------------------------------------------------ learning layer helpers
def vendor_w(Ftr):
    return int(np.floor(C['VENDOR_W_FACTOR'] * np.median(Ftr.sum(1))))


def seeded_init(DIM, U, W, gen):
    w = np.zeros((DIM, U), np.int8)
    for u in range(U):
        w[gen.choice(DIM, W, replace=False), u] = 1
    return w.reshape(1, 1, DIM, U)


def potentials(F, Wt):
    """Exact integer potentials X@W via float32 BLAS (A14). F: (N, DIM) {0,1}; Wt: (DIM, U) {0,1}. Returns int32."""
    F = np.asarray(F); Wt = np.asarray(Wt)
    assert F.ndim == 2 and Wt.ndim == 2 and F.shape[1] == Wt.shape[0], (F.shape, Wt.shape)
    assert F.dtype.kind in 'iub' and Wt.dtype.kind in 'iub', 'binary integer inputs required'
    assert F.shape[1] < 2 ** 24
    P = F.astype(np.float32) @ Wt.astype(np.float32)
    assert P.size == 0 or (P.max() <= F.shape[1] and P.min() >= 0), 'non-binary input'
    assert np.all(P == np.rint(P)), 'inexact float32 product'
    return P.astype(np.int32)


def group_scores(P, NC, NPC, seen, trained=None):
    """Class scores (N, NC) as float32 group max of unit potentials; classes not in `seen` get -inf.
    trained (U,) bool: masked readout, units with threshold_learning == 0 are excluded; a class with no trained unit -> -inf."""
    P = np.asarray(P, np.float32).reshape(len(P), NC, NPC)
    if trained is not None:
        P = np.where(np.asarray(trained, bool).reshape(1, NC, NPC), P, -np.inf)
    S = P.max(2)
    mask = np.zeros(NC, bool); mask[list(seen)] = True
    S[:, ~mask] = -np.inf
    return S


def evaluate(S, y, seen, base, new, cand=None, device=None, per_class=True, full_conf=False):
    """Exact tie-random accuracy (credit ismax[y] / sum ismax; no RNG). Rows: test images whose class is in `seen`.
    Columns (candidate classes): `cand`, default `seen` (primary readout); cand = all classes gives the V6-style
    unrestricted readout. Also: argmax over cand (first index), optional device argmax (first index over ALL columns of
    `device`), per-class accuracy, expected confusion mass of new-class images on base vs new candidates, within-new
    accuracy among the seen new classes, HA."""
    seen = sorted(int(c) for c in seen); base = [int(c) for c in base]
    cand = seen if cand is None else sorted(int(c) for c in cand)
    assert set(seen) <= set(cand)
    new_seen = [int(c) for c in new if int(c) in seen]
    keep = np.isin(y, seen); Ss = np.asarray(S, np.float32)[keep][:, cand]; yk = np.asarray(y)[keep]
    pos = {c: i for i, c in enumerate(cand)}; yp = np.array([pos[int(c)] for c in yk], dtype=np.int64)
    mx = Ss.max(1, keepdims=True); ismax = Ss == mx
    all_ninf = np.isneginf(mx[:, 0])
    credit = ismax[np.arange(len(yp)), yp] / ismax.sum(1)
    am = Ss.argmax(1) == yp
    out = {'n_all_neginf_rows': int(all_ninf.sum())}
    if device is not None:
        dv = np.asarray(device)[keep].argmax(1) == yk
    for name, cls in (('base', base), ('new', new_seen), ('all', seen)):
        m = np.isin(yk, cls)
        if not cls or not m.any():
            continue
        out[name] = {'exp': float(credit[m].mean()), 'argmax': float(am[m].mean()), 'n': int(m.sum())}
        if device is not None:
            out[name]['device'] = float(dv[m].mean())
    if 'new' in out and 'base' in out:
        for k in ('exp', 'argmax') + (('device',) if device is not None else ()):
            b, n = out['base'][k], out['new'][k]
            out.setdefault('HA', {})[k] = float(2 * b * n / (b + n)) if b + n > 0 else 0.0
        dist = ismax / ismax.sum(1, keepdims=True)
        mn = np.isin(yk, new_seen); isb = np.isin(cand, base)
        out['new_to_base_mass'] = float(dist[mn][:, isb].sum(1).mean())
        out['new_to_new_mass'] = float(dist[mn][:, ~isb].sum(1).mean())
        cols = [pos[c] for c in new_seen]                      # within-new accuracy among the seen new classes (A10)
        Sn = Ss[mn][:, cols]; ynn = np.array([new_seen.index(int(c)) for c in yk[mn]], dtype=np.int64)
        imn = Sn == Sn.max(1, keepdims=True)
        out['within_new_exp'] = float((imn[np.arange(len(ynn)), ynn] / imn.sum(1)).mean())
    if per_class:
        out['per_class'] = {str(c): float(credit[yk == c].mean()) for c in seen if np.any(yk == c)}
    if full_conf:
        dist = ismax / ismax.sum(1, keepdims=True); Cm = np.zeros((len(seen), len(cand)))
        for i, c in enumerate(seen):
            r = yk == c
            if r.any():
                Cm[i] = dist[r].mean(0)
        out['confusion'] = Cm.round(6).tolist(); out['confusion_rows'] = seen; out['confusion_cols'] = cand
    return out


def chip_check_idx(seed, n_test):
    """Fixed subset of test_30 rows on which the on-chip forward must equal the host potentials (D-19)."""
    return np.sort(stream('chipcheck', seed).choice(n_test, C['N_CHIP_CHECK'], replace=False))


# ------------------------------------------------------------------ statistics
def tcrit(level, df):
    from scipy import stats
    return float(stats.t.ppf(0.5 + level / 2, df))


def corr_factor(n, rho0):
    return 1.0 / n + rho0 / (1.0 - rho0)


def corrected_t(d, rho0=None):
    """Nadeau-Bengio corrected t for per-fold differences d: (mean, se, t, df, one-sided p for mean > 0)."""
    from scipy import stats
    rho0 = C['RHO0'] if rho0 is None else rho0
    d = np.asarray(d, float); n = len(d); sd = d.std(ddof=1)
    se = sd * math.sqrt(corr_factor(n, rho0))
    t = d.mean() / se if se > 0 else (math.inf if d.mean() > 0 else (-math.inf if d.mean() < 0 else 0.0))
    return dict(mean=float(d.mean()), se=float(se), t=float(t), df=n - 1, p_greater=float(stats.t.sf(t, n - 1)), n=n)


def fieller(a, b, rho0=None, level=None):
    """Fieller-type set {r : |T(r)| <= t_{(1+level)/2, n-1}} for theta = mean(a)/mean(b), T(r) = mean(a - r b)/SE(r),
    SE(r) = s_{a-rb} sqrt(1/n + rho0/(1-rho0)). Closed form (quadratic in r).
    kind: 'bounded' | 'unbounded' (whole line) | 'two-ray' ((-inf, LB] U [UB, inf), returned as LB=-inf, UB=inf with rays)."""
    rho0 = C['RHO0'] if rho0 is None else rho0; level = C['LEVEL'] if level is None else level
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a)
    ma, mb = a.mean(), b.mean(); Saa, Sbb = a.var(ddof=1), b.var(ddof=1)
    Sab = float(((a - ma) * (b - mb)).sum() / (n - 1))
    tt = tcrit(level, n - 1) ** 2 * corr_factor(n, rho0)
    qa = mb ** 2 - tt * Sbb; qb = -2 * (ma * mb - tt * Sab); qc = ma ** 2 - tt * Saa
    disc = qb ** 2 - 4 * qa * qc
    est = float(ma / mb) if mb != 0 else float('nan')
    if qa > 0:
        sq = math.sqrt(max(disc, 0.0))
        return dict(kind='bounded', LB=float((-qb - sq) / (2 * qa)), UB=float((-qb + sq) / (2 * qa)), est=est)
    if disc < 0 or qa == 0:
        return dict(kind='unbounded', LB=-math.inf, UB=math.inf, est=est)
    sq = math.sqrt(disc); r1, r2 = sorted([(-qb - sq) / (2 * qa), (-qb + sq) / (2 * qa)])
    return dict(kind='two-ray', LB=-math.inf, UB=math.inf, rays=[float(r1), float(r2)], est=est)


def s5a(b, rho0=None, level=None):
    """S5(a): one-sided (1+level)/2 lower bound of mean(host - c) with the Fieller SE > 7.5 points (A2). b in points."""
    rho0 = C['RHO0'] if rho0 is None else rho0; level = C['LEVEL'] if level is None else level
    b = np.asarray(b, float); n = len(b)
    lb = b.mean() - tcrit(level, n - 1) * b.std(ddof=1) * math.sqrt(corr_factor(n, rho0))
    return dict(LB=float(lb), holds=bool(lb > C['S5A_MIN']))


def region(new_set, ha_set, s5a_holds, r0=None):
    """D-REG map (c1 §3, completed): S, A, B, C, D, E, NL. Sets are fieller() dicts."""
    r0 = C['R0'] if r0 is None else r0
    if not s5a_holds:
        return 'NL'
    if new_set['kind'] != 'bounded':
        return 'E'
    LB, UB = new_set['LB'], new_set['UB']
    ha_ok = ha_set['kind'] == 'bounded' and ha_set['LB'] > r0
    if UB < r0:
        return 'C'
    if UB < 1:
        return 'B' if (LB > r0 and ha_ok) else 'D'
    if LB > 1 and ha_ok:
        return 'S'
    if r0 < LB <= 1 and ha_ok:
        return 'A'
    return 'E'


def holm(pvals, alpha=None):
    """Holm step-down. pvals: dict name -> p (NaN treated as 1). Returns dict name -> rejected (bool)."""
    alpha = C['ALPHA_HOLM'] if alpha is None else alpha
    items = sorted(pvals.items(), key=lambda kv: (1.0 if kv[1] is None or np.isnan(kv[1]) else kv[1], kv[0]))
    m = len(items); out = {}; stop = False
    for i, (k, p) in enumerate(items):
        p = 1.0 if p is None or np.isnan(p) else p
        if not stop and p <= alpha / (m - i):
            out[k] = True
        else:
            stop = True; out[k] = False
    return out


# ------------------------------------------------------------------ I/O
def atomic_write(path, writer):
    """writer(tmp_path) writes the file; it is fsynced, then renamed over `path`, then the directory is fsynced."""
    d = os.path.dirname(os.path.abspath(path)); os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix='.tmp_', suffix=os.path.splitext(path)[1]); os.close(fd)
    try:
        writer(tmp)
        with open(tmp, 'rb') as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    dfd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _jsonable(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.bool_,)): return bool(o)
    raise TypeError(type(o))


def atomic_json(path, obj):
    def w(p):
        with open(p, 'w') as fh:
            json.dump(obj, fh, indent=1, default=_jsonable)
    atomic_write(path, w)


def atomic_npz(path, **arrays):
    atomic_write(path, lambda p: np.savez_compressed(p, **arrays))


def sha256_file(path, n=None):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()[:n] if n else h.hexdigest()


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def packbits_weights(Wt):
    Wt = np.asarray(Wt).reshape(-1, np.asarray(Wt).shape[-1])
    assert set(np.unique(Wt).tolist()) <= {0, 1}
    return np.packbits(Wt.astype(bool), axis=0), Wt.shape


def unpack_weights(packed, shape):
    return np.unpackbits(packed, axis=0, count=shape[0]).astype(np.int8).reshape(shape)


def validate_output(path):
    """Shell step validator: the file exists and loads (json/npz/h5 dir); used by `python v7_common.py validate OUT`."""
    if not os.path.exists(path):
        return False
    try:
        if path.endswith('.json'):
            json.load(open(path))
        elif path.endswith('.npz'):
            z = np.load(path); [z[k].shape for k in z.files]
        elif os.path.isdir(path):
            return os.path.exists(f'{path}/model_quant_trunk.h5') and os.path.exists(f'{path}/manifest.json')
        return True
    except Exception:
        return False


# ------------------------------------------------------------------ freeze, deviations, test-image guard, chip lock
class FreezeError(RuntimeError):
    pass


def verify_freeze(freeze_file=None, repo=None, script=None, deviation=None, deviations_file=None):
    """Every line 'sha256  relative/path' of the freeze file must match (a later line for the same path, appended by a
    DEVIATIONS_V7.md entry, supersedes the earlier one); the calling script must be listed; a --deviation ID must exist."""
    freeze_file = freeze_file or FREEZE_FILE; repo = repo or REPO; deviations_file = deviations_file or DEVIATIONS
    if not os.path.exists(freeze_file):
        raise FreezeError(f'no freeze file {freeze_file}')
    listed = {}
    for line in open(freeze_file):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        h, p = line.split(None, 1); p = p.lstrip('*'); listed[p] = h
    dev_ids = set()
    if deviation is not None:
        txt = open(deviations_file).read() if os.path.exists(deviations_file) else ''
        dev_ids = set(re.findall(r'^##\s*(DEV-\d+)', txt, re.M))
        if deviation not in dev_ids:
            raise FreezeError(f'unknown deviation {deviation}')
    for p, h in listed.items():                        # a later line for the same path (deviation) supersedes
        full = p if os.path.isabs(p) else os.path.join(repo, p)
        if not os.path.exists(full) or sha256_file(full) != h:
            raise FreezeError(f'hash mismatch or missing: {p}')
    if script is not None:
        rel = os.path.relpath(os.path.abspath(script), repo)
        if rel not in listed:
            raise FreezeError(f'script not in freeze file: {rel}')
    return True


_FROZEN_OK = None


def load_image(path, freeze_check=None):
    """A6: the only image loader of V7. Before verify_freeze() has passed in this process, an image under the real data
    root may be opened only if it lies in EOC_depression/train/ (15 deg); every other path under the root (test_30,
    test_45, test_60, test, SOC_40classes, ...) requires the freeze."""
    global _FROZEN_OK
    ap_ = os.path.realpath(path); root = os.path.realpath(DATA_ROOT) + os.sep
    if ap_.startswith(root) and not ap_.startswith(f'{root}{EOC}/train/'):
        if _FROZEN_OK is None:
            try:
                (freeze_check or verify_freeze)(); _FROZEN_OK = True
            except FreezeError:
                _FROZEN_OK = False; raise
        if not _FROZEN_OK:
            raise FreezeError(f'non-training image before freeze: {path}')
    from PIL import Image
    return np.array(Image.open(ap_).convert('L'), dtype=np.uint8)


def freeze_time(freeze_file=None):
    """UTC epoch seconds from the first line '# frozen_at <ISO8601>' of the freeze file (fixed; deviations append lines)."""
    import datetime as dt
    with open(freeze_file or FREEZE_FILE) as fh:
        first = fh.readline().strip()
    m = re.match(r'^#\s*frozen_at\s+(\S+)$', first)
    if not m:
        raise FreezeError('freeze file lacks the "# frozen_at <ISO8601>" header line')
    t = dt.datetime.fromisoformat(m.group(1).replace('Z', '+00:00'))
    if t.tzinfo is None:
        raise FreezeError('frozen_at must carry a time zone (Z or +00:00)')
    return t.timestamp()


def chip_lock(path=None, wait_s=None):
    """R10: one chip process at a time. Returns the open lock file (keep a reference). Waits up to wait_s seconds
    (default env V7_CHIP_WAIT, else 14400), then exits 75. wait_s = 0: fail immediately."""
    import time as _t
    path = path or f'{RUNS}/chip.lock'
    wait_s = float(os.environ.get('V7_CHIP_WAIT', 14400)) if wait_s is None else float(wait_s)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, 'a+'); t0 = _t.monotonic()
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except BlockingIOError:
            if _t.monotonic() - t0 >= wait_s:
                print(f'chip lock held: {path}', file=sys.stderr); sys.exit(75)
            _t.sleep(2.0)


def chip_device(wait_s=600):
    """The AKD1500 device, taken AFTER chip_lock(). akida.devices() lists no device while another process has it open;
    wait up to wait_s, then exit 75 (retryable) instead of crashing with an IndexError."""
    import time as _t, akida
    t0 = _t.monotonic()
    while True:
        d = akida.devices()
        if d:
            return d[0]
        if _t.monotonic() - t0 >= wait_s:
            print('no akida device available', file=sys.stderr); sys.exit(75)
        _t.sleep(5.0)


def write_meta(out_path, script, argv, t_wall, extra=None):
    """<out>.meta.json: script SHA, argv, package versions, wall time (c1 §4 conventions)."""
    import importlib.metadata as md
    vers = {}
    for p in ('akida', 'cnn2snn', 'tensorflow', 'numpy', 'scipy', 'scikit-learn'):
        try:
            vers[p] = md.version(p)
        except Exception:
            vers[p] = None
    meta = dict(script=os.path.relpath(os.path.abspath(script), REPO), script_sha=sha256_file(script), argv=list(argv),
                versions=vers, wall_s=round(float(t_wall), 2), loadavg=os.getloadavg(),
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                freeze_sha256=sha256_file(FREEZE_FILE) if os.path.exists(FREEZE_FILE) else None)
    if extra:
        meta.update(extra)
    base = out_path[:-5] if out_path.endswith('.json') else (out_path[:-4] if out_path.endswith('.npz') else out_path)
    atomic_json(base + '.meta.json', meta)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'validate':
        sys.exit(0 if validate_output(sys.argv[2]) else 1)
    if len(sys.argv) >= 2 and sys.argv[1] == 'verify':
        try:
            verify_freeze(script=sys.argv[2] if len(sys.argv) > 2 else None)
        except FreezeError as e:
            print(f'FREEZE CHECK FAILED: {e}', file=sys.stderr); sys.exit(1)
        sys.exit(0)
    print(__doc__)
