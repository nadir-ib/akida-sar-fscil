"""Synthetic V7 results trees for the aggregate and validator tests (no real data, no chip).
Files are written exactly in the exp/V7_SCHEMA.md shape, with the SPEC of v7_validate_fold.py (arms, repeats, cases,
readouts, heads, score and weight keys), at small dimensions (SMALL_DIMS) so that a full 8-fold tree takes seconds.

Value model (points; fractions in the files). Fold effects are equicorrelated across folds with rho_true, independent
across channels:
  host NCM(aug), case K, test t:  c + A kfac[K] tfac[t] (1 + hsd zH_f)
  other host heads:               c + ratio_h (host NCM(aug) - c) + 0.3 z_hf          (host_plain: x 0.95)
  chip/software learner L:        c + theta_L (host NCM(aug) - c) + sd_fold zL_f,K    (theta_L = theta x rel_L)
  per repeat: fold value + sd_within (e_r - mean e)   -> the fold mean is exactly the fold value (U21 exactness)
  base: host 55 + 2 zB_f, chip 56 + 2 zB_f + 0.5 zb_L; session 0 (base only) +5; 5q session s: new + 0.5(5-s), base + 0.4(5-s)
  HA per repeat = 2bn/(b+n); per_class = level + zero-sum deviations (class means equal the level exactly).
Scores (.npz) are random integers (chip) / floats (host) with a true-class bonus; they do not reproduce the modelled
JSON values (the score-derived analyses are descriptive). make_v6_tree() converts the V6 EOC result JSONs (existing
files only) into the V7 primary shape for the V6 reproduction test."""
import os, sys, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP)
import v7_common as vc
import v7_validate_fold as vf

C = vc.C
SMALL_DIMS = dict(n_base=35, n_new=5, n_train=4, n_val=2, n_pool=40, n_test=4, n_test45=4, dim=64, img=8, n_copies=4, n_chip_check=16)
REL = dict(F=1.0, F_sw=1.0, F_sw_alt=1.0, F_sw_eps=1.0, F1=0.9, F1_sw=0.9, C10=0.85, C10_sw=0.85, CR=0.7, F_file=1.0)
HEAD_RATIO = dict(ncm=1.0, cl2n=1.02, teen=1.03, binproto=0.95, slda=1.1, slda_frozen=1.08, fecam=1.12, ridge=1.0, ranpac=1.05,
                  multiproto10=0.97, logreg=1.15, nn1=0.8, ncm_cont=1.1, fecam_cont=1.2)
WEIGHT_DERIVE = {'F_sw': ('F', 0.01), 'F_sw_eps': ('F', 0.02), 'F1_sw': ('F1', 0.01)}   # F_sw_alt: independent (different init)
DEFAULT = dict(theta=0.8, A=17.5, hsd=0.32, sd_fold=1.44, sd_within=2.47, rho_true=0.125, base_host=55.0, base_chip=56.0,
               kfac={1: 0.6, 5: 1.0, 10: 1.25}, tfac={'test30': 1.0, 'test45': 0.7}, seed=[2027, 99],
               theta_arm={}, sd_arm={}, masked_shift=1.0, device_shift=-0.5)


class Model:
    """Fold-level values (points) for every learner, case and test set."""

    def __init__(self, p, n_folds=8):
        self.p = p; self.c = C['CHANCE']; g = np.random.default_rng(p['seed']); r = p['rho_true']
        self.keys = (['H', 'B'] + [f'h_{h}' for h in HEAD_RATIO] + [f'L_{a}_{K}' for a in REL for K in (1, 5, 10)]
                     + [f'b_{a}' for a in REL])
        zc = g.standard_normal(len(self.keys)); zf = g.standard_normal((n_folds, len(self.keys)))
        Z = math.sqrt(r) * zc[None, :] + math.sqrt(1 - r) * zf
        self.z = {k: Z[:, i] for i, k in enumerate(self.keys)}

    def host(self, f, K, t, head='ncm', plain=False):
        p = self.p; c = self.c
        h = c + p['A'] * p['kfac'][K] * p['tfac'][t] * (1 + p['hsd'] * self.z['H'][f])
        if head != 'ncm' or plain:
            h = c + HEAD_RATIO[head] * (0.95 if plain else 1.0) * (h - c) + 0.3 * self.z[f'h_{head}'][f]
        return h

    def chip(self, f, arm, K, t):
        p = self.p; c = self.c
        th = p['theta_arm'].get(arm, p['theta'] * REL[arm]); sd = p['sd_arm'].get(arm, p['sd_fold'])
        return c + th * (self.host(f, K, t) - c) + sd * self.z[f'L_{arm}_{K}'][f]

    def base(self, f, learner):
        b = self.p['base_host'] + 2 * self.z['B'][f]
        if learner in REL:
            b += self.p['base_chip'] - self.p['base_host'] + 0.5 * self.z[f'b_{learner}'][f]
        return b


FAST_IO = [False]                                      # tests may switch off fsync for throwaway trees (same content)


def _wjson(path, obj):
    if FAST_IO[0]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as fh:
            fh.write(json.dumps(obj, default=vc._jsonable))
    else:
        vc.atomic_json(path, obj)


def _check(x, what):
    if not np.all((x >= 0) & (x <= 100)):
        raise ValueError(f'synthetic value outside [0, 100] points: {what}')
    return x


_SHOT_CACHE = {}


def _shots(ynp, pool_az, seed, rep, K, shot_mode):
    key = (seed, rep, K, shot_mode, ynp.tobytes(), pool_az.tobytes())
    if key not in _SHOT_CACHE:
        _SHOT_CACHE[key] = vc.shots(ynp, pool_az, seed, rep, K, shot_mode)
    return _SHOT_CACHE[key]


def rep_values(level, sd, R, g):
    e = g.standard_normal(R); return level + sd * (e - e.mean())


def edict(b, n, seen, nb, per, g, device=None):
    """Evaluate-dict shape (v7_common.evaluate) with modelled values b, n (fractions); n None = base-only session."""
    base_seen = [c for c in seen if c < nb]; new_seen = [c for c in seen if c >= nb]
    am = lambda x: min(1.0, x + 0.003)                  # argmax != exp (audit B minor 10)
    d = {'n_all_neginf_rows': 0, 'base': {'exp': b, 'argmax': am(b), 'n': len(base_seen) * per}}
    if new_seen:
        d['new'] = {'exp': n, 'argmax': am(n), 'n': len(new_seen) * per}
        ha = 2 * b * n / (b + n) if b + n > 0 else 0.0
        d['HA'] = {'exp': ha, 'argmax': am(ha)}
        d['new_to_base_mass'] = 0.5; d['new_to_new_mass'] = 0.5; d['within_new_exp'] = min(1.0, n + 0.4)
    a = (len(base_seen) * b + len(new_seen) * (n or 0.0)) / len(seen)
    d['all'] = {'exp': a, 'argmax': am(a), 'n': len(seen) * per}
    if device is not None:
        for k in ('base', 'new', 'all'):
            if k in d:
                d[k]['device'] = max(0.0, d[k]['exp'] + device)
        if 'HA' in d:
            bb, nn_ = d['base']['device'], d['new']['device']
            d['HA']['device'] = 2 * bb * nn_ / (bb + nn_) if bb + nn_ > 0 else 0.0
    dev_b = g.normal(0, 0.02, len(base_seen)); dev_b -= dev_b.mean()
    pc = {str(c): float(b + x) for c, x in zip(base_seen, dev_b)}
    if new_seen:
        dev_n = g.normal(0, 0.01, len(new_seen)); dev_n -= dev_n.mean()
        pc.update({str(c): float(n + x) for c, x in zip(new_seen, dev_n)})
    d['per_class'] = pc
    return d


def fold_inputs(f, dims, g):
    nb, nn = dims['n_base'], dims['n_new']; nc = nb + nn
    ynp = np.repeat(np.arange(nn), dims['n_pool']).astype(np.int32)
    pool_az = np.concatenate([np.sort(g.choice(72, dims['n_pool'], replace=False)) * 5 for _ in range(nn)]).astype(np.int32)
    yte = np.repeat(np.arange(nc), dims['n_test']).astype(np.int32); yte45 = np.repeat(np.arange(nc), dims['n_test45']).astype(np.int32)
    return ynp, pool_az, yte, yte45


def write_runs(path, name, f, kind, R, shot_mode, readouts, val, dims, seed, ynp, pool_az, g, cases=None, tests=vf.TESTS,
               chip=False, per_class=True, extra=None, sdw=DEFAULT['sd_within']):
    """val(K, mode, test, readout, session, n_sessions) -> (base_level, new_level) in points (new None for base-only)."""
    nb, nn = dims['n_base'], dims['n_new']; base = list(range(nb)); new = list(range(nb, nb + nn))
    runs = []
    for K, mode in (cases or vf.CASES):
        shots_by_rep = {rep: _shots(ynp, pool_az, seed, rep, K, shot_mode) for rep in range(R)}
        nses = vf.n_sessions(mode, nn)
        # per-repeat values with exact fold means, per (session, test, readout)
        cube = {}
        for s in range(nses):
            for t in tests:
                for ro in readouts:
                    b_lvl, n_lvl = val(K, mode, t, ro, s, nses)
                    bsd = 1.0; nsd = min(sdw, max(n_lvl, 0.0) / 6) if n_lvl is not None else 0   # keeps every repeat in [0, 100]
                    bv = _check(rep_values(b_lvl, bsd, R, g), f'{name} base')
                    nv = _check(rep_values(n_lvl, nsd, R, g), f'{name} new') if n_lvl is not None else [None] * R
                    cube[(s, t, ro)] = (bv, nv)
        for rep in range(R):
            order = [nb + i for i in vc.seq_order(seed, rep, nn)] if mode == 'seq' else None
            sessions = []
            for s in range(nses):
                seen = base if s == 0 else (base + new if mode == 'step' else base + sorted(order[:s]))
                sd = {'seen': seen}
                for t in tests:
                    per = dims['n_test45'] if t == 'test45' else dims['n_test']
                    sd[t] = {}
                    for ro in readouts:
                        bv, nv = cube[(s, t, ro)]
                        e = edict(bv[rep] / 100, None if nv[rep] is None else nv[rep] / 100, seen, nb, per, g,
                                  device=(DEFAULT['device_shift'] / 100) if (chip and ro == 'seen') else None)
                        if not per_class:
                            e.pop('per_class')
                        sd[t][ro] = e
                sessions.append(sd)
            run = {'rep': rep, 'K': K, 'mode': mode, 'shot_mode': shot_mode, 'order': order,
                   'shots': {str(nb + c): ix for c, ix in shots_by_rep[rep].items()}, 'sessions': sessions}
            if kind == 'chip_hw':
                run['chip_check_rows'] = [dims['n_chip_check']] * nses
                run['predict_classes_agree'] = 1.0
            if chip:
                run['trained_per_class'] = [int(x) for x in g.integers(1, 4, nb + nn)]
            if extra:
                run.update(extra)
            runs.append(run)
    cfg = {'synthetic': True}
    if chip:
        cfg['eps'] = name == 'F_sw_eps'                 # as fscil_chip_v7.py: flag in config, value per row
        mp = 0.1 if name == 'F_sw_eps' else C['OPT_DEFAULTS']['min_plasticity']
        for r in runs:
            r['optimizer'] = dict(initial_plasticity=1.0, min_plasticity=mp, plasticity_decay=0.25, learning_competition=C['LC'])
    _wjson(path, {'arm': name, 'fold': f, 'kind': kind, 'config': cfg, 'runs': runs})


def value_fns(model, f):
    """val(K, mode, test, readout, session, n_sessions) -> (base, new) levels in points for host heads and chip arms."""
    p = model.p

    def val_host(head, plain):
        def v(K, mode, t, ro, s, nses):
            hd = ro
            kk = 5 if mode == 'seq' else K
            n = model.host(f, kk, t, hd, plain)
            b = model.base(f, 'host')
            if s == 0:
                return b + 5, None
            if mode == 'seq':
                return b + 0.4 * (nses - 1 - s), n + 0.5 * (nses - 1 - s)
            return b, n
        return v

    def val_chip(arm):
        def v(K, mode, t, ro, s, nses):
            kk = 5 if mode == 'seq' else K
            n = model.chip(f, arm, kk, t); b = model.base(f, arm)
            if ro == 'masked':
                n = n + p['masked_shift']
            if ro == 'all':                             # unrestricted readout differs from 'seen' in every case
                n = n - (1.0 if (mode == 'seq' and s < nses - 1) else 0.3)
            if s == 0:
                return b + 5, None
            if mode == 'seq':
                return b + 0.4 * (nses - 1 - s), n + 0.5 * (nses - 1 - s)
            return b, n
        return v

    return val_host, val_chip


def _primary(fd, f, model, dims, seed, ynp, pool_az, g, cases, write_done):
    """Primary-only fold: F ('seen') and host_aug ('ncm'), test_30, no per_class (U21 speed)."""
    sdw = model.p['sd_within']; val_host, val_chip = value_fns(model, f)
    write_runs(f'{fd}/arms/F.json', 'F', f, 'chip_hw', C['R_PRIMARY'], 'acq', ('seen',), val_chip('F'), dims, seed, ynp, pool_az,
               g, cases=cases, tests=('test30',), chip=True, per_class=False, sdw=sdw)
    write_runs(f'{fd}/host/host_aug.json', 'host_aug', f, 'host', C['R_PRIMARY'], 'acq', ('ncm',), val_host('ncm', False),
               dims, seed, ynp, pool_az, g, cases=cases, tests=('test30',), per_class=False, sdw=sdw)
    if write_done:
        _wjson(f'{fd}/DONE', dict(fold=f, synthetic=True, primary_only=True))


def make_fold(root, f, model, dims=SMALL_DIMS, primary_only=False, write_done=True, primary_cases=((1, 'step'), (5, 'step'), (10, 'step'))):
    p = model.p; sdw = p['sd_within']
    g = np.random.default_rng([2027, 555, f]); fd = vf.fold_dir(root, f); seed = vc.fold_seed(f)
    nb, nn = dims['n_base'], dims['n_new']; nc = nb + nn
    ynp, pool_az, yte, yte45 = fold_inputs(f, dims, np.random.default_rng([2027, 556, f]))
    names = [f'T{i:02d}' for i in range(40)]; new_t = names[5 * f:5 * f + 5]; base_t = sorted(set(names) - set(new_t))
    sub = {t: f'S{int(np.random.default_rng([2027, 557, i]).integers(12))}' for i, t in enumerate(names)}
    _wjson(f'{root}/manifests/EOC_f{f}.json', dict(fold=f, base_types=base_t, new_types=new_t, synthetic=True,   # real shape
                                                   classes={t: dict(subclass=sub[t], role='new' if t in new_t else 'base') for t in names}))
    D = dims['dim']; ntr, nva, npl = nb * dims['n_train'], nb * dims['n_val'], nn * dims['n_pool']
    if primary_only:
        _primary(fd, f, model, dims, seed, ynp, pool_az, g, list(primary_cases), write_done)
        return
    nte, nte45 = nc * dims['n_test'], nc * dims['n_test45']
    bits = lambda *s: (g.random(s) < 0.2).astype(np.uint8)
    ytr = np.repeat(np.arange(nb), dims['n_train']).astype(np.int32); yva = np.repeat(np.arange(nb), dims['n_val']).astype(np.int32)
    vc.atomic_npz(f'{fd}/feat/f_clite.npz', Ftr=bits(ntr, D), ytr=ytr, tr_az=(g.integers(0, 72, ntr) * 5).astype(np.int32),
                  Fva=bits(nva, D), yva=yva, va_az=(g.integers(0, 72, nva) * 5).astype(np.int32), Fnp=bits(npl, D), ynp=ynp,
                  pool_az=pool_az, Fnp_aug=bits(npl, dims['n_copies'], D), Fte=bits(nte, D), yte=yte, Fte45=bits(nte45, D), yte45=yte45)
    vc.atomic_json(f'{fd}/feat/f_clite.json', dict(seed=seed, ceil=0.5, dim=D, synthetic=True))
    val_host, val_chip = value_fns(model, f)
    # ---- full fold
    open_w = lambda rel, txt: vc.atomic_write(f'{fd}/{rel}', lambda q: open(q, 'w').write(txt))
    open_w('PREP_OK', 'synthetic\n'); open_w('B1ft/model_quant_trunk.h5', 'synthetic h5 placeholder\n')
    vc.atomic_json(f'{fd}/B1ft/manifest.json', dict(epochs=1, synthetic=True, attempt=1))
    for cg in C['CEIL_GRID']:
        vc.atomic_json(f'{fd}/occ/occ_{cg}.json', dict(ceil=cg, occupancy=0.17, synthetic=True))
    vc.atomic_json(f'{fd}/occ/clite_choice.json', dict(ceil=0.5, synthetic=True))
    vc.atomic_json(f'{fd}/host/host_tuning.json', dict(synthetic=True))
    img = dims['img']
    vc.atomic_npz(f'{fd}/arrays.npz', Xtr=np.zeros((ntr, img, img, 1), np.uint8), ytr=ytr, tr_az=np.zeros(ntr, np.int32),
                  Xva=np.zeros((nva, img, img, 1), np.uint8), yva=yva, va_az=np.zeros(nva, np.int32),
                  Xnp=np.zeros((npl, img, img, 1), np.uint8), ynp=ynp, pool_az=pool_az,
                  Xte=np.zeros((nte, img, img, 1), np.uint8), yte=yte, Xte45=np.zeros((nte45, img, img, 1), np.uint8), yte45=yte45)
    vc.atomic_npz(f'{fd}/feat/c_cont.npz', **{k: np.zeros((n, 8), np.float16) for k, n in
                                               (('Ctr', ntr), ('Cva', nva), ('Cnp', npl), ('Cnp_aug', npl), ('Cte', nte), ('Cte45', nte45))})
    onehot = np.eye(nc, dtype=np.float32)[yte]; W_ref = {}; S_ref = {}; gw = np.random.default_rng([2027, 558, f])   # weights: own stream
    for arm, (kind, R, sm, rule) in vf.CHIP_ARMS.items():
        write_runs(f'{fd}/arms/{arm}.json', arm, f, kind, R, sm, vf.CHIP_READOUTS, val_chip(arm), dims, seed, ynp, pool_az, g, chip=True, sdw=sdw)
        sc = {}
        for rep in range(R):
            for K in vf.SCORE_KS:
                k = vf.score_key(rep, K, sm)
                if arm in WEIGHT_DERIVE and WEIGHT_DERIVE[arm][0] in S_ref:      # software twin: reference with 2p rows redrawn
                    x = S_ref[WEIGHT_DERIVE[arm][0]][k].copy(); m = gw.random(nte) < 2 * WEIGHT_DERIVE[arm][1]
                    x[m] = (gw.integers(0, 40, (int(m.sum()), nc)) + 12 * onehot[m]).astype(np.float16); sc[k] = x
                else:
                    sc[k] = (gw.integers(0, 40, (nte, nc)) + 12 * onehot).astype(np.float16)
        S_ref[arm] = sc
        vc.atomic_npz(f'{fd}/arms/{arm}_scores.npz', **sc)
        tm = [dict(rep=rep, K=K, mode=mode, fit_s=[0.5 + 0.01 * K] + [0.002 * K * (5 if mode == 'step' else 1)] * (vf.n_sessions(mode, nn) - 1))
              for rep in range(R) for K, mode in vf.CASES]                       # as fscil_chip_v7.py {ARM}_timing.json
        _wjson(f'{fd}/arms/{arm}_timing.json', tm)
        if arm == 'F' and f == 0:
            _wjson(f'{fd}/arms/F_fit_timing.json', dict(points=[dict(n=n, rep=r, fit_s=0.01 + 0.0014 * n) for n in (25, 125, 400, 800) for r in range(3)]))
        rows = -(-D // 8); W = {}
        for rep in range(R):
            for K, mode in vf.CASES:
                U = nc * vf.npc(rule, K)
                for s in range(vf.n_sessions(mode, nn)):
                    k = vf.weight_key(rep, K, mode, s)
                    if arm in WEIGHT_DERIVE and WEIGHT_DERIVE[arm][0] in W_ref:      # software twin: reference XOR p-flips
                        ref, pf = WEIGHT_DERIVE[arm]; Wr = W_ref[ref]
                        flip = np.packbits(gw.random((rows * 8, U)) < pf, axis=0)
                        W[k] = Wr[k] ^ flip; W[k + '_TL'] = Wr[k + '_TL'].copy()
                    else:
                        W[k] = gw.integers(0, 256, (rows, U)).astype(np.uint8); W[k + '_TL'] = gw.integers(0, 2, U).astype(np.int8)
        W_ref[arm] = W
        vc.atomic_npz(f'{fd}/arms/{arm}_weights.npz', **W)
    for hf, (R, sm) in vf.HOST_FILES.items():
        plain = hf.startswith('host_plain')
        write_runs(f'{fd}/host/{hf}.json', hf, f, 'host', R, sm, vf.HOST_HEADS,
                   lambda K, mode, t, ro, s, nses, plain=plain: val_host(ro, plain)(K, mode, t, ro, s, nses), dims, seed, ynp, pool_az, g, sdw=sdw)
        sc = {vf.score_key(rep, K, sm, hd): (g.random((nte, nc)) + 0.5 * onehot).astype(np.float32)
              for rep in range(R) for K in vf.SCORE_KS for hd in vf.HOST_HEADS}
        vc.atomic_npz(f'{fd}/host/{hf}_scores.npz', **sc)
    if write_done:
        ok, errs = vf.validate(root, f, dims)
        if not ok:
            raise RuntimeError(f'synthetic fold {f} failed validation: {errs[:5]}')


def make_tree(root, primary_only=False, fail=(), skip=(), dims=SMALL_DIMS, primary_cases=((1, 'step'), (5, 'step'), (10, 'step')), **params):
    p = dict(DEFAULT); p.update(params)
    model = Model(p)
    for f in range(C['N_FOLDS']):
        if f in skip:
            continue
        if f in fail:
            _wjson(f'{vf.fold_dir(root, f)}/FAILED', dict(fold=f, synthetic=True, reasons=['injected failure']))
            continue
        make_fold(root, f, model, dims, primary_only, primary_cases=primary_cases)
    return model


# ------------------------------------------------------------------ V6 EOC -> V7 primary shape (existing V6 files only)
def make_v6_tree(root):
    """F and host_aug, K in {1,5,10} step, test30, readouts 'seen'/'ncm'; values tie_random (chip) / ncm (host); V6 is
    10-way with 5 base classes, so class counts differ from V7 (the reproduction uses only the fold means)."""
    V6 = f'{vc.REPO}/runs_v6/atr'
    for f in range(8):
        c6 = json.load(open(f'{V6}/EOC_f{f}/v6/F.json')); h6 = json.load(open(f'{V6}/EOC_f{f}/v6/host_aug.json'))
        def conv(r, chip):
            fin = r['chip']['final'] if chip else r['ncm']['final']
            g = (lambda k: fin[k]['tie_random']) if chip else (lambda k: fin[k])
            e = {'base': {'exp': g('base')}, 'new': {'exp': g('novel')}, 'all': {'exp': g('all')}, 'HA': {'exp': fin['HA']},
                 'n_all_neginf_rows': 0}
            return {'rep': r['rep'], 'K': r['K'], 'mode': 'step', 'shot_mode': 'acq', 'order': None, 'shots': {},
                    'sessions': [{'seen': [], 'test30': {}}, {'seen': [], 'test30': {'seen' if chip else 'ncm': e}}]}
        runs_c = [conv(r, True) for r in c6['runs'] if r['mode'] == 'step']
        runs_h = [conv(r, False) for r in h6['runs'] if r['mode'] == 'step']
        fd = vf.fold_dir(root, f)
        vc.atomic_json(f'{fd}/arms/F.json', {'arm': 'F', 'fold': f, 'kind': 'chip_hw', 'config': {'v6': True}, 'runs': runs_c})
        vc.atomic_json(f'{fd}/host/host_aug.json', {'arm': 'host_aug', 'fold': f, 'kind': 'host', 'config': {'v6': True}, 'runs': runs_h})
        vc.atomic_json(f'{fd}/DONE', dict(fold=f, synthetic=True, v6=True))
