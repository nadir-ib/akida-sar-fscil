"""V7 chip and software learning arms (c1 PLAN §4.7 + FINAL_PLAN A1, A5, A14, A16; schema exp/V7_SCHEMA.md).
Input: feat/f_clite.npz of one fold (binary spike-generator features; base classes 0..34, new 35..39).
The edge layer (InputData 1-bit + FullyConnected, AkidaUnsupervised, learning competition 0.1) LEARNS on the AKD1500
(backend hw) or in the akida software backend (sw). After the base session and after every incremental session the
weights and threshold_learning are read back and every test set is scored on the host as X@W (exact float32 BLAS);
on hw an on-chip forward of a fixed 1,000-image test_30 subset must equal the host potentials or the run aborts.
Initial weights are seeded (W ones per unit, stream init) and set before map(). Randomness: v7_common streams only;
evaluation consumes none. Per-repeat checkpoints make the run resumable; nothing here prints an accuracy."""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_common as vc

C = vc.C
ARMS = {   # name: backend, NPC ('rule' = max(1, K//2)), W ('vendor' | int), aug shots, init alt, explicit min_plasticity, R, shot mode
    'F':        dict(backend='hw', npc=10, w='vendor', aug=True, alt=False, eps=False, R=C['R_PRIMARY'], shot_mode='acq'),
    'F_file':   dict(backend='hw', npc=10, w='vendor', aug=True, alt=False, eps=False, R=C['R_OTHER'], shot_mode='file'),
    'F_sw':     dict(backend='sw', npc=10, w='vendor', aug=True, alt=False, eps=False, R=C['R_PRIMARY'], shot_mode='acq'),
    'F_sw_alt': dict(backend='sw', npc=10, w='vendor', aug=True, alt=True, eps=False, R=C['R_PRIMARY'], shot_mode='acq'),
    'F_sw_eps': dict(backend='sw', npc=10, w='vendor', aug=True, alt=False, eps=True, R=C['R_PRIMARY'], shot_mode='acq'),
    'F1':       dict(backend='hw', npc=1, w='vendor', aug=True, alt=False, eps=False, R=C['R_PRIMARY'], shot_mode='acq'),
    'F1_sw':    dict(backend='sw', npc=1, w='vendor', aug=True, alt=False, eps=False, R=C['R_PRIMARY'], shot_mode='acq'),
    'C10':      dict(backend='hw', npc=10, w=C['W_C10'], aug=False, alt=False, eps=False, R=C['R_OTHER'], shot_mode='acq'),
    'C10_sw':   dict(backend='sw', npc=10, w=C['W_C10'], aug=False, alt=False, eps=False, R=C['R_OTHER'], shot_mode='acq'),
    'CR':       dict(backend='hw', npc='rule', w=C['W_C10'], aug=False, alt=False, eps=False, R=C['R_OTHER'], shot_mode='acq'),
}


class ChipMismatch(RuntimeError):
    pass


def parse_cases(s):
    return [(int(c[:-1]), 'step' if c[-1] == 's' else 'seq') for c in s.split(',')]


def build(backend, DIM, U, W, NC, w0, eps, dev=None):
    import akida
    from akida import InputData, FullyConnected, AkidaUnsupervised
    m = akida.Model()
    m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
    m.add(FullyConnected(units=U, activation=False, name='edge'))
    if eps:   # A5 F_sw_eps: min_plasticity passed explicitly as a Python float (perturbation control)
        opt = AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=C['LC'], min_plasticity=0.1)
    else:     # exactly the V6 call (fscil_chip_v6.py:62): three arguments, float32 defaults
        opt = AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=C['LC'])
        for k, v in C['OPT_DEFAULTS'].items():
            assert float(getattr(opt, k)) == v, (k, getattr(opt, k), v)
    m.compile(optimizer=opt)
    m.layers[-1].set_variable('weights', w0)
    if backend == 'hw':
        m.map(dev, hw_only=True)
        assert len(m.sequences) == 1 and len(m.sequences[0].passes) == 1
    else:
        assert m.device is None and str(m.sequences[0].backend).endswith('Software'), m.sequences
    assert np.array_equal(np.asarray(m.layers[-1].get_variable('weights')), w0), 'initial weights changed by map()'
    return m, {k: float(getattr(opt, k)) for k in ('initial_plasticity', 'min_plasticity', 'plasticity_decay', 'learning_competition')}


def readback(m, DIM, U):
    Wt = np.asarray(m.layers[-1].get_variable('weights')).reshape(DIM, U)
    TL = np.asarray(m.layers[-1].get_variable('threshold_learning')).ravel()
    return Wt, TL


def score_session(Fs, ys, Wt, TL, NC, NPC, seen, base, new):
    """Readouts per V7_SCHEMA: seen (primary, + device argmax over all groups), all (unrestricted), masked."""
    P = vc.potentials(Fs, Wt)
    S_all = vc.group_scores(P, NC, NPC, range(NC))
    S_mask = vc.group_scores(P, NC, NPC, range(NC), trained=TL > 0)
    return {'seen': vc.evaluate(S_all, ys, seen, base, new, device=S_all),
            'all': vc.evaluate(S_all, ys, seen, base, new, cand=range(NC)),
            'masked': vc.evaluate(S_mask, ys, seen, base, new)}, S_all


def run_rep(Z, meta, arm, cfg, rep, cases, dev, chk_idx, save_scores_K):
    Ftr, ytr, Fnp, ynp, pool_az = Z['Ftr'], Z['ytr'], Z['Fnp'], Z['ynp'], Z['pool_az']
    Fnp_aug = Z['Fnp_aug'] if cfg['aug'] else None
    tests = {'test30': (Z['Fte'], Z['yte']), 'test45': (Z['Fte45'], Z['yte45'])}
    NB, NN = meta['n_base'], meta['n_new']; NC = NB + NN; DIM = Ftr.shape[1]; seed = meta['seed']
    BASE, NEW = list(range(NB)), list(range(NB, NC))
    W = meta['W_vendor'] if cfg['w'] == 'vendor' else int(cfg['w'])
    X4 = lambda F: np.ascontiguousarray(F.reshape(len(F), 1, 1, DIM).astype(np.uint8))
    rows, weights, scores, timing = [], {}, {}, []
    for K, mode in cases:
        NPC = max(1, K // 2) if cfg['npc'] == 'rule' else int(cfg['npc']); U = NC * NPC
        w0 = vc.seeded_init(DIM, U, W, vc.init_stream(seed, rep, K, mode, alt=cfg['alt']))
        m, opt = build(cfg['backend'], DIM, U, W, NC, w0, cfg['eps'], dev)
        sh = {c + NB: v for c, v in vc.shots(ynp, pool_az, seed, rep, K, cfg['shot_mode']).items()}
        sessions = vc.sessions_for(mode, seed, rep, NEW)
        pm = vc.base_order(seed, rep, len(Ftr))
        t0 = time.perf_counter(); m.fit(X4(Ftr[pm]), ytr[pm].astype(np.int32)); t_fit = [time.perf_counter() - t0]
        seen, sess_out, chip_check = list(BASE), [], []
        for si in range(len(sessions) + 1):
            if si > 0:
                idx = np.concatenate([sh[c] for c in sessions[si - 1]])
                items = vc.presentation(idx, cfg['aug'], vc.present_stream(seed, rep, K, mode, si), C['N_COPIES'])
                Xs = np.stack([Fnp[i] if j < 0 else Fnp_aug[i, j] for i, j in items])
                ys = np.array([NB + int(ynp[i]) for i, _ in items], np.int32)
                t0 = time.perf_counter(); m.fit(X4(Xs), ys); t_fit.append(time.perf_counter() - t0)
                seen = seen + list(sessions[si - 1])
            Wt, TL = readback(m, DIM, U)
            pk, _ = vc.packbits_weights(Wt)
            weights[f'r{rep}_K{K}_{mode}_s{si}'] = pk; weights[f'r{rep}_K{K}_{mode}_s{si}_TL'] = TL.astype(np.int32)
            if cfg['backend'] == 'hw':
                Pc = np.asarray(m.forward(X4(Z['Fte'][chk_idx]))).reshape(len(chk_idx), U).astype(np.int64)
                Ph = vc.potentials(Z['Fte'][chk_idx], Wt).astype(np.int64)
                if not np.array_equal(Pc, Ph):
                    raise ChipMismatch(f'on-chip potentials differ from host X@W: rep {rep} K {K} {mode} session {si}, '
                                       f'{int((Pc != Ph).sum())} entries')
                chip_check.append(int(len(chk_idx)))
            ev = {}
            for tname, (Fs, ys_) in tests.items():
                ev[tname], S_all = score_session(Fs, ys_, Wt, TL, NC, NPC, seen, BASE, NEW)
                if tname == 'test30' and si == len(sessions) and mode == 'step' and K in save_scores_K:
                    scores[f'r{rep}_K{K}_{cfg["shot_mode"]}'] = S_all.astype(np.float16)
                    assert np.array_equal(scores[f'r{rep}_K{K}_{cfg["shot_mode"]}'].astype(np.float32), S_all)
            sess_out.append({'seen': list(seen), **ev})
        extra = {}
        if cfg['backend'] == 'hw':      # unit u -> class u // NPC and first-index ties: enforced on every hardware case
            pc = np.asarray(m.predict_classes(X4(Z['Fte'][chk_idx]), num_classes=NC)).ravel()
            S = vc.group_scores(vc.potentials(Z['Fte'][chk_idx], Wt), NC, NPC, range(NC))
            extra['predict_classes_agree'] = float((pc == S.argmax(1)).mean())
            if extra['predict_classes_agree'] != 1.0:
                raise ChipMismatch(f'predict_classes differs from the host group-max argmax: rep {rep} K {K} {mode}')
        w_init = w0.reshape(DIM, U)
        base_units = np.arange(U) // NPC < NB
        rows.append(dict(rep=rep, K=K, mode=mode, shot_mode=cfg['shot_mode'], NPC=NPC, W=W, U=U,
                         order=[s[0] for s in sessions] if mode == 'seq' else None,
                         shots={str(c): [int(i) for i in v] for c, v in sh.items()},
                         sessions=sess_out,
                         trained_per_class=[int(x) for x in (TL > 0).reshape(NC, NPC).sum(1)],
                         changed_units_vs_init=int((Wt != w_init).any(0).sum()),
                         changed_base_units_vs_init=int((Wt != w_init).any(0)[base_units].sum()),
                         init_sha=vc.sha_array(w0), final_weight_sha=vc.sha_array(Wt), optimizer=opt,
                         chip_check_rows=chip_check, **extra))
        timing.append(dict(rep=rep, K=K, mode=mode, fit_s=t_fit))
    return rows, weights, scores, timing


def fit_timing(Z, meta, cfg, dev, n_list=(25, 125, 400, 800), reps=3):
    """D-EFF (fold 0): on-chip fit seconds for n new samples after the base session (fresh model each time)."""
    Ftr, ytr = Z['Ftr'], Z['ytr']; NB, NN = meta['n_base'], meta['n_new']; NC = NB + NN; DIM = Ftr.shape[1]
    W = meta['W_vendor']; U = NC * 10; X4 = lambda F: np.ascontiguousarray(F.reshape(len(F), 1, 1, DIM).astype(np.uint8))
    pool = np.concatenate([Z['Fnp'], Z['Fnp_aug'].reshape(-1, DIM)]); ypool = np.concatenate([Z['ynp'], np.repeat(Z['ynp'], C['N_COPIES'])]) + NB
    out = []
    for n in n_list:
        for r in range(reps):
            w0 = vc.seeded_init(DIM, U, W, vc.stream('fittime_init', meta['seed'], n, r))
            m, _ = build('hw', DIM, U, W, NC, w0, False, dev)
            m.fit(X4(Ftr), ytr.astype(np.int32))
            sel = vc.stream('fittime_sel', meta['seed'], n, r).choice(len(pool), n, replace=False)
            t0 = time.perf_counter(); m.fit(X4(pool[sel]), ypool[sel].astype(np.int32)); out.append(dict(n=n, rep=r, fit_s=time.perf_counter() - t0))
    ns = np.array([o['n'] for o in out], float); ts = np.array([o['fit_s'] for o in out])
    slope, icpt = np.polyfit(ns, ts, 1)
    return dict(points=out, slope_s_per_sample=float(slope), intercept_s=float(icpt))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('features'); ap.add_argument('--arm', required=True, choices=list(ARMS))
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--repeats', type=int, default=None, help='default: the arm R (30 or 10)')
    ap.add_argument('--cases', default='1s,5s,10s,5q')
    ap.add_argument('--stop-after', type=int, default=None, help='tests only: exit 0 after this many new repeats')
    ap.add_argument('--fit-timing', action='store_true')
    ap.add_argument('--check-predict-classes', action='store_true', help='kept for compatibility; the check now always runs on hw')
    ap.add_argument('--require-freeze', action='store_true', help='runner sets this after the freeze')
    A = ap.parse_args(argv)
    if A.require_freeze:
        vc.verify_freeze(script=__file__)
    cfg = ARMS[A.arm]; R = A.repeats if A.repeats is not None else cfg['R']
    Z = dict(np.load(A.features)); meta = json.load(open(A.features[:-4] + '.json'))
    assert meta['n_base'] == C['N_BASE'] and meta['n_new'] == C['N_NEW'], meta
    lock = dev = None
    if cfg['backend'] == 'hw' or A.fit_timing:
        import akida
        lock = vc.chip_lock(); dev = vc.chip_device()
    out = f'{A.out_dir}/{A.arm}.json'; ck = f'{A.out_dir}/ckpt'; os.makedirs(ck, exist_ok=True)
    t_start = time.perf_counter()
    if A.fit_timing and not vc.validate_output(f'{A.out_dir}/{A.arm}_fit_timing.json'):
        vc.atomic_json(f'{A.out_dir}/{A.arm}_fit_timing.json', fit_timing(Z, meta, cfg, dev))
    cases = parse_cases(A.cases); chk_idx = vc.chip_check_idx(meta['seed'], len(Z['Fte']))
    ident = dict(arm=A.arm, cfg=cfg, R=R, cases=A.cases, features_sha256=vc.sha256_file(A.features), script_sha256=vc.sha256_file(__file__))
    idp = f'{ck}/{A.arm}.inputs.json'
    if os.path.exists(idp):
        old = json.load(open(idp))
        if old != json.loads(json.dumps(ident)):
            raise RuntimeError(f'checkpoints in {ck} were made with different inputs; refusing to mix ({idp})')
    else:
        vc.atomic_json(idp, ident)
    done_new = 0
    for rep in range(R):
        base = f'{ck}/{A.arm}.r{rep}'
        if all(vc.validate_output(base + s) for s in ('.json', '_w.npz', '_s.npz', '_t.json')):
            continue
        rows, weights, scores, timing = run_rep(Z, meta, A.arm, cfg, rep, cases, dev, chk_idx, (5, 10))
        vc.atomic_npz(base + '_w.npz', **weights); vc.atomic_npz(base + '_s.npz', **scores)
        vc.atomic_json(base + '_t.json', timing); vc.atomic_json(base + '.json', rows)
        print(f'[{A.arm}] rep {rep + 1}/{R} done', flush=True)
        done_new += 1
        if A.stop_after is not None and done_new >= A.stop_after:
            return 0
    runs, W_all, S_all, T_all = [], {}, {}, []
    for rep in range(R):
        base = f'{ck}/{A.arm}.r{rep}'
        runs += json.load(open(base + '.json')); T_all += json.load(open(base + '_t.json'))
        W_all.update(dict(np.load(base + '_w.npz'))); S_all.update(dict(np.load(base + '_s.npz')))
    res = dict(arm=A.arm, fold=meta.get('fold'), kind='chip_hw' if cfg['backend'] == 'hw' else 'chip_sw',
               config={**cfg, 'R': R, 'cases': A.cases, 'LC': C['LC'], 'W': meta['W_vendor'] if cfg['w'] == 'vendor' else cfg['w'],
                       'features': os.path.relpath(os.path.abspath(A.features), vc.REPO), 'features_meta_sha': meta.get('sha')},
               runs=runs)
    vc.atomic_npz(f'{A.out_dir}/{A.arm}_weights.npz', **W_all)
    vc.atomic_npz(f'{A.out_dir}/{A.arm}_scores.npz', **S_all)
    vc.atomic_json(f'{A.out_dir}/{A.arm}_timing.json', T_all)
    vc.atomic_json(out, res)
    vc.write_meta(out, __file__, sys.argv if argv is None else argv, time.perf_counter() - t_start)
    print(f'[{A.arm}] written {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
