"""ADDENDUM V7-P3 (docs/paper/evidence/v7_posthoc_p3/ADDENDUM_V7_P3.md): shared helpers for exp/v7_posthoc_p3_*.py.

POST HOC with respect to FROZEN_PROTOCOL_V7 (DEV-010); host-only; akida SOFTWARE backend only (no device is listed or
mapped). Frozen modules are imported unchanged: v7_common, v7_posthoc, v7_aggregate, v7_validate_fold,
host_baselines_v7, fscil_chip_v7 and docs/paper/evidence/review_pubscope/scripts/{rule_core, rule_sweep_tune}.
Nothing is written under runs_v7/ or under any existing evidence/v7*/ directory; outputs go to
docs/paper/evidence/v7_posthoc_p3/ only.

Test guard (VERIFY_prefreeze M-1): every function that reads a test array or a saved test-score matrix (load_fold with
dry=False, load_yte, saved_scores, chain_target) calls require_gate(). The gate opens only through open_test_gate(script),
which runs v7_common.verify_freeze on docs/paper/evidence/v7_posthoc_p3/FREEZE_P3.sha256 (every listed hash must match and
the calling script must be listed). Before the freeze that file does not exist, so any non-dry test read raises.
--dry runs never open the gate: load_fold(dry=True) returns training-side arrays only and need_test() raises DryStop.
open_synthetic_gate() exists only for v7_posthoc_p3_synthcheck.py and refuses unless OUT points into dry/synth.
Run with: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/<script>.py"""
import os, sys, json, math, time, warnings
REPO = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{REPO}/exp')
sys.path.insert(0, f'{REPO}/docs/paper/evidence/review_pubscope/scripts')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
import numpy as np
import v7_common as vc
import v7_posthoc as vp
import v7_aggregate as va
import v7_validate_fold as vf
import host_baselines_v7 as hb
import fscil_chip_v7 as fc
import rule_core as rc

C = vc.C
RUNS = f'{REPO}/runs_v7'
OUT = f'{REPO}/docs/paper/evidence/v7_posthoc_p3'
DRY_OUT = f'{OUT}/dry'
NB, NN, NC = C['N_BASE'], C['N_NEW'], C['N_BASE'] + C['N_NEW']
FOLDS, R = list(range(C['N_FOLDS'])), C['R_PRIMARY']
K, MODE = 5, 'step'
LABEL = ('ADDENDUM V7-P3 (DEV-010): POST HOC with respect to FROZEN_PROTOCOL_V7; descriptive; host-only; akida '
         'software backend; not confirmatory')
ORACLE = 'oracle operating point: offset swept on the test scores (as Table 4); the configuration itself was chosen on base data'
BOOT_SEED = [2027, 4242, 310]          # P3-2a fold-cluster bootstrap (new sub-index of the V7 BOOT_SEED)
CHAIN = vp.CHAIN                       # the 7 swept chain members of Table 4 (common-base target)
SPEC = f'{OUT}/ADDENDUM_V7_P3.md'
FREEZE_P3 = f'{OUT}/FREEZE_P3.sha256'
_GATE = dict(open=False, how=None)


class TestGateClosed(RuntimeError):
    """A test array or saved test-score matrix was requested before open_test_gate() succeeded."""


def open_test_gate(script):
    vc.verify_freeze(freeze_file=FREEZE_P3, script=script)      # raises vc.FreezeError before the freeze
    _GATE.update(open=True, how=f'verify_freeze({os.path.relpath(FREEZE_P3, REPO)}, {os.path.basename(script)})')


def open_synthetic_gate():
    if not os.path.realpath(OUT).startswith(os.path.realpath(f'{DRY_OUT}/synth')):
        raise TestGateClosed('synthetic gate only with OUT inside dry/synth')
    _GATE.update(open=True, how='synthetic (dry/synth only)')


def require_gate():
    if not _GATE['open']:
        raise TestGateClosed('test data requested before the P3 freeze check (open_test_gate) passed')


def env_meta(extra_files=()):
    """m-12: package versions, the spec's SHA-256 and the SHA-256 of every P3 script (and of extra files)."""
    import glob, platform, scipy, sklearn
    try:
        import akida; ak = akida.__version__
    except Exception as e:                                       # recorded, not fatal for host-only scripts
        ak = repr(e)
    files = [SPEC] + sorted(glob.glob(f'{REPO}/exp/v7_posthoc_p3_*.py')) + list(extra_files)
    return dict(python=platform.python_version(), akida=ak, numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, gate=_GATE['how'],
                sha256={os.path.relpath(p, REPO): vc.sha256_file(p) for p in files if os.path.exists(p)})


class DryStop(Exception):
    """Raised by load_fold(dry=True): a --dry run must stop before any test-set array is read."""


def feat_path(f):
    return f'{RUNS}/EOC_f{f}/feat/f_clite.npz'


def cont_path(f):
    return f'{RUNS}/EOC_f{f}/feat/c_cont.npz'


def meta(f):
    return json.load(open(feat_path(f)[:-4] + '.json'))


TRAIN_KEYS = ('Ftr', 'ytr', 'tr_az', 'Fva', 'yva', 'Fnp', 'ynp', 'pool_az', 'Fnp_aug')
TEST_KEYS = ('Fte', 'yte')


def load_fold(f, dry, cont=False):
    """Training-side arrays always; test arrays (Fte, yte, and Cte if cont) only when dry is False."""
    z = np.load(feat_path(f)); Z = {k: z[k] for k in TRAIN_KEYS}
    if cont:
        zc = np.load(cont_path(f)); Z.update({k: zc[k] for k in ('Ctr', 'Cva', 'Cnp', 'Cnp_aug')})
    if dry:
        return Z
    require_gate()
    Z.update({k: z[k] for k in TEST_KEYS})
    if cont:
        Z['Cte'] = zc['Cte']
    return Z


def need_test(Z):
    if 'Fte' not in Z:
        raise DryStop('test arrays requested in a --dry run')


def load_yte(f):
    require_gate()
    return np.load(feat_path(f))['yte']


def approx_bits(Carr, ceil):
    """cnn2snn 1-bit QuantizedReLU rule (exp/extract_continuous_v7.py, F8): bit = x > ceil/2, on the stored float16."""
    return (np.asarray(Carr) > np.float16(ceil) / np.float16(2)).astype(np.uint8)


def ceilings(f):
    """P3-4a: the fold's registered ceiling and its two neighbours in the registered CEIL_GRID."""
    g = C['CEIL_GRID']; c = float(meta(f)['ceil']); i = g.index(c)
    assert 0 < i < len(g) - 1, f'fold {f}: registered ceiling {c} has no neighbour on both sides'
    return dict(lo=g[i - 1], c=c, hi=g[i + 1])


def approx_fold(Z, ceil):
    """Replace the chip bits by approximate host bits at `ceil` (needs load_fold(..., cont=True))."""
    A = dict(Z)
    A['Ftr'] = approx_bits(Z['Ctr'], ceil); A['Fva'] = approx_bits(Z['Cva'], ceil)
    A['Fnp'] = approx_bits(Z['Cnp'], ceil); A['Fnp_aug'] = approx_bits(Z['Cnp_aug'], ceil)
    if 'Cte' in Z:
        A['Fte'] = approx_bits(Z['Cte'], ceil)
    A['W'] = vc.vendor_w(A['Ftr'])
    return A


# ------------------------------------------------------------------ the rule (arm F_sw generalised)
def rule_run(f, cfg, rep, Z, *, epochs=1, npc=None, W=None, per_sample=False, log_base=False, score=True):
    """Arm F_sw at K = 5 'step', acquisition shots, augmented presentation, streams of fscil_chip_v7.run_rep and
    rule_core.test_rep. Options (diagnostics only): epochs = the identical item list presented `epochs` times in a row;
    npc = units per class; W = connections per unit (default rule_core.W_of(cfg, W_vendor)); per_sample = present the new
    session one item per fit() call and log every update; log_base = the same for the base session.
    With the registered configuration and no option it reproduces runs_v7/EOC_f*/arms/F_sw_scores.npz bit for bit."""
    m_ = meta(f); seed = m_['seed']; Ftr, ytr = Z['Ftr'], Z['ytr']; DIM = Ftr.shape[1]
    NPC = int(npc if npc is not None else cfg['npc']); U = NC * NPC
    Wn = int(W) if W is not None else rc.W_of(cfg, m_['W_vendor'])
    w0 = vc.seeded_init(DIM, U, Wn, vc.init_stream(seed, rep, K, MODE, alt=False))
    m, stored = rc.build_sw(DIM, U, Wn, NC, w0, cfg)
    sh = {c + NB: v for c, v in vc.shots(Z['ynp'], Z['pool_az'], seed, rep, K, 'acq').items()}
    sessions = vc.sessions_for(MODE, seed, rep, list(range(NB, NC))); assert len(sessions) == 1
    pm = vc.base_order(seed, rep, len(Ftr))
    out = dict(W=Wn, NPC=NPC, U=U, optimizer=stored, shots={str(c): [int(i) for i in v] for c, v in sh.items()})
    Xb, yb = Ftr[pm], ytr[pm].astype(np.int32)
    if log_base:
        out['base_events'] = fit_logged(m, Xb, yb, DIM, U, NPC)
    else:
        m.fit(rc.X4(Xb, DIM), yb)
    Wb, TLb = fc.readback(m, DIM, U); out['W_base'] = Wb.copy(); out['TL_base'] = TLb.copy()
    idx = np.concatenate([sh[c] for c in sessions[0]])
    items = vc.presentation(idx, True, vc.present_stream(seed, rep, K, MODE, 1), C['N_COPIES'])
    Xs = np.stack([Z['Fnp'][i] if j < 0 else Z['Fnp_aug'][i, j] for i, j in items])
    ys = np.array([NB + int(Z['ynp'][i]) for i, _ in items], np.int32)
    item_shot = np.array([i for i, _ in items])                     # pool index of the shot each item came from
    if epochs > 1:
        Xs = np.concatenate([Xs] * epochs); ys = np.concatenate([ys] * epochs); item_shot = np.concatenate([item_shot] * epochs)
    if per_sample:
        out['events'] = fit_logged(m, Xs, ys, DIM, U, NPC, item_shot=item_shot)
    else:
        m.fit(rc.X4(Xs, DIM), ys)
    Wt, TL = fc.readback(m, DIM, U)
    out.update(w0=w0.reshape(DIM, U), Wt=Wt, TL=TL, items=items, samples={c: np.concatenate(
        [Z['Fnp'][sh[c]].astype(np.float64), Z['Fnp_aug'][sh[c]].reshape(-1, DIM).astype(np.float64)]) for c in sh})
    if score:
        need_test(Z)
        S = vc.group_scores(vc.potentials(Z['Fte'], Wt), NC, NPC, range(NC))
        out['S'] = S
    return out


def fit_logged(m, X, y, DIM, U, NPC, item_shot=None):
    """Present X one row per fit() call; after each, read back weights, threshold_learning, threshold and thswap and
    log every unit that changed (P3-2b black-box probe). Returns a list of event dicts (one per changed unit)."""
    L = m.layers[-1]
    prev, prevTL = fc.readback(m, DIM, U)
    prevTH = np.asarray(L.get_variable('threshold')).ravel().copy(); prevSW = np.asarray(L.get_variable('thswap')).ravel().copy()
    upd = np.zeros(U, int); ev = []
    for t in range(len(X)):
        x = X[t].astype(bool)
        Pb = vc.potentials(X[t:t + 1], prev)[0]
        lab_units = np.arange(int(y[t]) * NPC, (int(y[t]) + 1) * NPC)
        m.fit(rc.X4(X[t:t + 1], DIM), y[t:t + 1])
        Wn, TLn = fc.readback(m, DIM, U)
        TH = np.asarray(L.get_variable('threshold')).ravel(); SW = np.asarray(L.get_variable('thswap')).ravel()
        ch = np.where((Wn != prev).any(0) | (TLn != prevTL) | (TH != prevTH) | (SW != prevSW))[0]
        for u in ch:
            add = (Wn[:, u] == 1) & (prev[:, u] == 0); rem = (Wn[:, u] == 0) & (prev[:, u] == 1)
            upd[u] += 1
            ev.append(dict(t=t, label=int(y[t]), unit=int(u), unit_class=int(u) // NPC, k=int(upd[u]),
                           shot=None if item_shot is None else int(item_shot[t]),
                           n_add=int(add.sum()), n_rem=int(rem.sum()), add_in_x=int((add & x).sum()),
                           rem_out_x=int((rem & ~x).sum()), n_x=int(x.sum()),
                           avail=int((x & (prev[:, u] == 0)).sum()), ones_before=int(prev[:, u].sum()), ones_after=int(Wn[:, u].sum()),
                           P_before=int(Pb[u]), P_after=int(vc.potentials(X[t:t + 1], Wn[:, u:u + 1])[0, 0]),
                           P_max_label=int(Pb[lab_units].max()), P_max_all=int(Pb.max()),
                           is_label_argmax=bool(Pb[u] == Pb[lab_units].max()),
                           rank_in_label=int((Pb[lab_units] > Pb[u]).sum()),
                           n_eligible_label=int((Pb[lab_units] > prevTL[lab_units]).sum()),
                           is_eligible_argmax=bool(Pb[u] > prevTL[u] and Pb[u] == Pb[lab_units][Pb[lab_units] > prevTL[lab_units]].max()),
                           is_margin_argmax=bool(Pb[u] - prevTL[u] == (Pb[lab_units] - prevTL[lab_units]).max()),
                           TL_before=int(prevTL[u]), TL_after=int(TLn[u]), TH_before=int(prevTH[u]), TH_after=int(TH[u]),
                           SW_before=int(prevSW[u]), SW_after=int(SW[u])))
        prev, prevTL, prevTH, prevSW = Wn, TLn, TH.copy(), SW.copy()
    return ev


# ------------------------------------------------------------------ host heads (K5 step acq aug, test_30 only)
def host_session(Z, f, rep, cont=False):
    """hb.run_rep's session for K = 5 'step' acq aug, verbatim; returns the hb.Sess of the final (only) session."""
    seed = meta(f)['seed']; NEW = list(range(NB, NC))
    sh = {c + NB: v for c, v in vc.shots(Z['ynp'], Z['pool_az'], seed, rep, K, 'acq').items()}
    F, Faug = (Z['Cnp'], Z['Cnp_aug']) if cont else (Z['Fnp'], Z['Fnp_aug'])

    def samples(c):
        X = F[sh[c]].astype(np.float64)
        return np.concatenate([X, Faug[sh[c]].reshape(-1, F.shape[1]).astype(np.float64)])
    keys = {c: (rep, K, hb.SHOT_CODE['acq'], 1, c) for c in NEW}
    idx = np.concatenate([sh[c] for c in NEW])
    items = vc.presentation(idx, True, vc.present_stream(seed, rep, K, MODE, 1), C['N_COPIES'])
    iX = np.asarray([Z['Fnp'][i] if j < 0 else Z['Fnp_aug'][i, j] for i, j in items], np.float64)
    iy = np.asarray([NB + int(Z['ynp'][i]) for i, _ in items])
    return hb.Sess(list(range(NC)), {c: samples(c) for c in NEW}, keys, iX, iy, skey=(K, MODE, 1))


def host_ctx(Z, f, cont=False):
    need_test(Z)
    if cont:
        return hb.Ctx(Z['Ctr'], Z['ytr'], list(range(NB)), NC, {'test30': Z['Cte']}, binary=False, seed=meta(f)['seed'])
    return hb.Ctx(Z['Ftr'], Z['ytr'], list(range(NB)), NC, {'test30': Z['Fte']}, binary=True, seed=meta(f)['seed'])


def make_head(name, ctx, value, W=None):
    """Head instance as host_baselines_v7.build_heads constructs it, at hyperparameter `value`."""
    if name == 'ncm' or name == 'ncm_cont':
        return hb.NCM(ctx)
    if name == 'binproto':
        return hb.BinProto(ctx, W)
    if name == 'teen':
        return hb.TEEN(ctx, *value)
    if name == 'slda':
        return hb.SLDA(ctx, value, True)
    if name == 'fecam':
        return hb.FeCAM(ctx, value, hb.LIT['fecam']['tukey'])
    if name == 'fecam_cont':
        return hb.FeCAM(ctx, value, hb.LIT['fecam']['tukey'] if ctx.Xb.min() >= 0 else None)
    if name == 'ridge':
        return hb.Ridge(ctx, value)
    if name == 'logreg':
        return hb.LogReg(ctx, value)
    raise KeyError(name)


# ------------------------------------------------------------------ readouts (one repeat)
def rep_metrics(S, y, target=None, fixed=(30.0, 36.0), nb=NB):
    """Readouts of one score matrix: default base/new/HA (points, exact tie credit), maxHA, AUSUC (percent of the unit
    square), within-new 5-way, new->base mass, new-class accuracy on the exact frontier at `target` (common base) and
    at the fixed base levels. NaN = target outside the frontier (counted, never dropped)."""
    S = np.asarray(S, np.float64)
    if not np.all(np.isfinite(S)):
        raise RuntimeError('non-finite scores')
    beta, B, N, _ = vp.exact_frontier(S, y, nb); lev = vp.levels(B, N); b0, n0 = vp.default_point(S, y, nb)
    out = dict(base0=b0, new0=n0, ha0=float(vp.ha(b0, n0)), maxHA=float(vp.ha(B, N).max()), ausuc=100 * vp.ausuc(B, N),
               wn=vp.within_new(S, y, nb), n2b=vp.new_to_base_mass(S, y, nb))
    if target is not None:
        out['new_common'] = float(vp.new_at_exact(lev, target)[0])
    for b in fixed:
        out[f'new_at{int(b)}'] = float(vp.new_at_exact(lev, b)[0])
    return out


def per_class_wn(S, y, nb=NB):
    """Per new class: within-new 5-way accuracy (tie credit) and 40-way default accuracy, points; dict class -> (wn, new0)."""
    S = np.asarray(S, np.float64); cr = va.tie_credit(S, y); out = {}
    isn = y >= nb; crn = va.tie_credit(S[isn][:, nb:], y[isn] - nb)
    for c in range(nb, S.shape[1]):
        m = y == c
        out[c] = (100 * float(crn[y[isn] == c].mean()), 100 * float(cr[m].mean()))
    return out


def chain_target(f, Z):
    """Per repeat: the lowest default base accuracy among the 7 chain members of Table 4 (v7_posthoc.CHAIN), read from
    the saved score matrices. This is the 'common base' of the paper; adding P3 arms does not move it."""
    need_test(Z); require_gate()
    y = Z['yte']; files = {p: np.load(f'{RUNS}/EOC_f{f}/{p}') for p in {m[1] for m in CHAIN}}
    return np.array([min(vp.default_point(files[p][vf.score_key(rep, K, 'acq', h)], y)[0] for _, p, h in CHAIN)
                     for rep in range(R)])


def saved_scores(f, kind, name, rep):
    """Saved V7 score matrix: kind 'arm' -> arms/{name}_scores.npz; 'host' -> host/host_aug_scores.npz head `name`."""
    require_gate()
    if kind == 'arm':
        return np.load(f'{RUNS}/EOC_f{f}/arms/{name}_scores.npz')[vf.score_key(rep, K, 'acq')]
    return np.load(f'{RUNS}/EOC_f{f}/host/host_aug_scores.npz')[vf.score_key(rep, K, 'acq', name)]


# ------------------------------------------------------------------ fold-level statistics
def summarize_diff(a, b):
    """a, b: (8 folds, R repeats) per-repeat values; fold value = mean over defined repeats of a - b; Nadeau-Bengio
    corrected 95% interval (rho0 = 0.125, df = 7) via v7_posthoc.summarize; sign counts; NaN repeats counted."""
    d = np.asarray(a, float) - np.asarray(b, float)
    fm = [vp.fold_mean(row) for row in d]
    return vp.summarize([x for x, _ in fm], [n for _, n in fm])


def summarize_level(a):
    fm = [vp.fold_mean(row) for row in np.asarray(a, float)]
    return dict(per_fold=[x for x, _ in fm], mean=float(np.nanmean([x for x, _ in fm])),
                nan_repeats_total=int(sum(n for _, n in fm)))


def wording(s, up, down, null):
    """Pre-registered interpretation rule: interval above 0 -> `up`, below 0 -> `down`, else `null`."""
    if s is None or s.get('ci95') is None:
        return 'not estimable'
    lo, hi = s['ci95']
    return up if lo > 0 else (down if hi < 0 else null)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vc.atomic_json(path, obj)


def limit_threads(n):
    return hb.limit_threads(n)
