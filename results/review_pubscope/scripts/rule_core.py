"""POST HOC (review_pubscope, reviewer objection on tuning effort): core of the AkidaUnsupervised rule sweep.
Software backend only (akida 'sw'; no device is ever listed or mapped). Imports the frozen helpers of exp/v7_common.py,
exp/fscil_chip_v7.py (readback) and exp/host_baselines_v7.py (KeyGuard, TUNE_KEYS, PSEUDO_REP0, N_PSEUDO_*) unchanged.

pseudo_eval(): the host heads' D-TUNE pseudo-incremental split (host_baselines_v7.tune), reproduced line by line:
  pseudo-new = 5 of the 35 base types from stream ('pseudo', seed); pseudo-base = the other 30 (all their training rows);
  K = 5 acquisition-distinct plain shots of each pseudo-new type from its TRAINING rows (shots_acq on tr_az, shot stream
  rep = 1000 + p); presentation order stream ('pseudo', seed, 1, p), no copies; queries = Fva (band validation, all
  35 types); criterion = HA (exact tie credit) of pseudo-base and pseudo-new accuracy, mean over 5 pseudo-repeats.
  Rule-specific streams that the host heads did not need (seeded init, base presentation order) use the 'pseudo' stream
  with sub-indices 2 and 4, which no V7 script uses. The npz is opened through host_baselines_v7.KeyGuard(TUNE_KEYS),
  so the tuning code cannot read Fte, Fte45, Fnp or Fnp_aug.
test_rep(): arm F_sw at K = 5 'step', acquisition shots, augmented presentation, same streams as fscil_chip_v7.run_rep;
  only the layer configuration (LC, NPC, W, plasticity) may differ. Returns the seen-readout score matrix on test_30."""
import os, sys, json
REPO = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{REPO}/exp')
import numpy as np
import v7_common as vc
import fscil_chip_v7 as fc
import host_baselines_v7 as hb

C = vc.C
DEF_PL = (1.0, 0.1, 0.25)                      # vendor defaults (initial, min, decay); stored as float32
REGISTERED = dict(lc=0.1, npc=10, wf=1.0, ip=1.0, mp=0.1, pd=0.25)
_FEAT = {}


def feat_path(f):
    return f'{vc.RUNS}/EOC_f{f}/feat/f_clite.npz'


def fold_meta(f):
    return json.load(open(feat_path(f)[:-4] + '.json'))


def W_of(cfg, Wv):
    return int(Wv) if cfg['wf'] == 1.0 else int(round(cfg['wf'] * Wv))


def build_sw(DIM, U, W, NC, w0, cfg):
    """Software-backend layer as fscil_chip_v7.build(backend='sw', eps=False), with the rule parameters of cfg.
    Plasticity arguments are passed only when they differ from the vendor default, so the registered configuration is
    constructed with exactly the V7 three-argument call."""
    import akida
    from akida import InputData, FullyConnected, AkidaUnsupervised
    m = akida.Model()
    m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
    m.add(FullyConnected(units=U, activation=False, name='edge'))
    kw = {}
    for name, v, d in (('initial_plasticity', cfg['ip'], DEF_PL[0]), ('min_plasticity', cfg['mp'], DEF_PL[1]),
                       ('plasticity_decay', cfg['pd'], DEF_PL[2])):
        if v != d:
            kw[name] = float(v)
    opt = AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=float(cfg['lc']), **kw)
    stored = {k: float(getattr(opt, k)) for k in ('num_weights', 'num_classes', 'learning_competition',
                                                   'initial_plasticity', 'min_plasticity', 'plasticity_decay')}
    want = dict(num_weights=W, num_classes=NC, learning_competition=cfg['lc'], initial_plasticity=cfg['ip'],
                min_plasticity=cfg['mp'], plasticity_decay=cfg['pd'])
    for k, v in want.items():
        assert abs(stored[k] - float(np.float32(v))) < 1e-6, (k, stored[k], v)
    m.compile(optimizer=opt)
    m.layers[-1].set_variable('weights', w0)
    assert m.device is None and str(m.sequences[0].backend).endswith('Software'), m.sequences
    assert np.array_equal(np.asarray(m.layers[-1].get_variable('weights')), w0)
    return m, stored


def X4(F, DIM):
    return np.ascontiguousarray(F.reshape(len(F), 1, 1, DIM).astype(np.uint8))


# ------------------------------------------------------------------ pseudo-incremental split (base data only)
def pseudo_split(f):
    """Exactly host_baselines_v7.tune's split. Returns a dict; reads only TUNE_KEYS through KeyGuard."""
    if ('pseudo', f) in _FEAT:
        return _FEAT[('pseudo', f)]
    meta = fold_meta(f); seed = meta['seed']; NB = meta['n_base']
    Z = hb.KeyGuard(feat_path(f), hb.TUNE_KEYS)
    Ftr, ytr, tr_az, Fva, yva = (Z[k] for k in ('Ftr', 'ytr', 'tr_az', 'Fva', 'yva'))
    assert ytr.max() < NB and yva.max() < NB and set(np.unique(ytr)) == set(range(NB))
    pn = sorted(int(c) for c in vc.stream('pseudo', seed).choice(NB, hb.N_PSEUDO_NEW, replace=False))
    pb = [c for c in range(NB) if c not in pn]
    lab = np.empty(NB, int); lab[pb] = np.arange(len(pb)); lab[pn] = len(pb) + np.arange(len(pn))
    PB, PN = list(range(len(pb))), list(range(len(pb), NB))
    rb = np.where(np.isin(ytr, pb))[0]; rn = np.where(np.isin(ytr, pn))[0]
    ynp_p = lab[ytr[rn]] - len(pb); yq = lab[yva]
    shots = []
    for p in range(hb.N_PSEUDO_REPS):
        sh = vc.shots_acq(ynp_p, tr_az[rn], seed, hb.PSEUDO_REP0 + p, hb.K_PSEUDO)
        shots.append({len(pb) + c: [int(rn[i]) for i in v] for c, v in sh.items()})
    assert Z.read <= hb.TUNE_KEYS
    d = dict(seed=seed, NB=NB, Wv=meta['W_vendor'], Ftr=Ftr, ytr=ytr, Fva=Fva, yq=yq, lab=lab, PB=PB, PN=PN, rb=rb,
             pn=pn, pb=pb, shots=shots, keys_read=sorted(Z.read))
    _FEAT[('pseudo', f)] = d
    return d


def pseudo_eval(f, cfg):
    """Mean pseudo-HA over the 5 pseudo-repeats for one rule configuration; also per-rep base/new/HA (fractions)."""
    d = pseudo_split(f); seed, NB = d['seed'], d['NB']; Ftr, ytr, lab = d['Ftr'], d['ytr'], d['lab']
    DIM = Ftr.shape[1]; NPC = int(cfg['npc']); U = NB * NPC; W = W_of(cfg, d['Wv'])
    Xb, yb = Ftr[d['rb']], lab[ytr[d['rb']]].astype(np.int32)
    reps = []
    for p, sh in enumerate(d['shots']):
        w0 = vc.seeded_init(DIM, U, W, vc.stream('pseudo', seed, 2, p))
        m, stored = build_sw(DIM, U, W, NB, w0, cfg)
        pm = vc.stream('pseudo', seed, 4, p).permutation(len(Xb))
        m.fit(X4(Xb[pm], DIM), yb[pm])
        idx = np.concatenate([sh[c] for c in d['PN']])
        items = vc.presentation(idx, False, vc.stream('pseudo', seed, 1, p), C['N_COPIES'])   # host tuning order
        rows = [i for i, _ in items]
        m.fit(X4(Ftr[rows], DIM), lab[ytr[rows]].astype(np.int32))
        Wt, TL = fc.readback(m, DIM, U)
        S = vc.group_scores(vc.potentials(d['Fva'], Wt), NB, NPC, range(NB))
        ev = vc.evaluate(S, d['yq'], d['PB'] + d['PN'], d['PB'], d['PN'], per_class=False)
        reps.append(dict(base=ev['base']['exp'], new=ev['new']['exp'], HA=ev['HA']['exp'],
                         within_new=ev['within_new_exp']))
    return dict(HA=float(np.mean([r['HA'] for r in reps])), base=float(np.mean([r['base'] for r in reps])),
                new=float(np.mean([r['new'] for r in reps])), W=W, NPC=NPC, reps=reps, stored=stored)


# ------------------------------------------------------------------ test evaluation (as arm F_sw, K5 step, acq, aug)
def test_data(f):
    if ('test', f) not in _FEAT:
        Z = np.load(feat_path(f))
        _FEAT[('test', f)] = {k: Z[k] for k in ('Ftr', 'ytr', 'Fnp', 'ynp', 'pool_az', 'Fnp_aug', 'Fte', 'yte')}
    return _FEAT[('test', f)]


def test_rep(f, cfg, rep, K=5, mode='step'):
    meta = fold_meta(f); Z = test_data(f)
    Ftr, ytr, Fnp, ynp, pool_az, Fnp_aug = (Z[k] for k in ('Ftr', 'ytr', 'Fnp', 'ynp', 'pool_az', 'Fnp_aug'))
    NB, NN = meta['n_base'], meta['n_new']; NC = NB + NN; DIM = Ftr.shape[1]; seed = meta['seed']
    NEW = list(range(NB, NC)); NPC = int(cfg['npc']); U = NC * NPC; W = W_of(cfg, meta['W_vendor'])
    w0 = vc.seeded_init(DIM, U, W, vc.init_stream(seed, rep, K, mode, alt=False))
    m, stored = build_sw(DIM, U, W, NC, w0, cfg)
    sh = {c + NB: v for c, v in vc.shots(ynp, pool_az, seed, rep, K, 'acq').items()}
    sessions = vc.sessions_for(mode, seed, rep, NEW)
    assert len(sessions) == 1
    pm = vc.base_order(seed, rep, len(Ftr))
    m.fit(X4(Ftr[pm], DIM), ytr[pm].astype(np.int32))
    idx = np.concatenate([sh[c] for c in sessions[0]])
    items = vc.presentation(idx, True, vc.present_stream(seed, rep, K, mode, 1), C['N_COPIES'])
    Xs = np.stack([Fnp[i] if j < 0 else Fnp_aug[i, j] for i, j in items])
    ys = np.array([NB + int(ynp[i]) for i, _ in items], np.int32)
    m.fit(X4(Xs, DIM), ys)
    Wt, TL = fc.readback(m, DIM, U)
    S = vc.group_scores(vc.potentials(Z['Fte'], Wt), NC, NPC, range(NC))
    S16 = S.astype(np.float16)
    assert np.array_equal(S16.astype(np.float32), S)
    shots_json = {str(c): [int(i) for i in v] for c, v in sh.items()}
    return S16, dict(W=W, NPC=NPC, U=U, init_sha=vc.sha_array(w0), final_weight_sha=vc.sha_array(Wt),
                     trained_per_class=[int(x) for x in (TL > 0).reshape(NC, NPC).sum(1)], shots=shots_json,
                     optimizer=stored)
