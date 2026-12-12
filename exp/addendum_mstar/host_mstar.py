"""Addendum V7-M host heads on the same binary features, shots and session order as the learning arms. The frozen V7
code exp/host_baselines_v7.py is imported unchanged: head classes, build_heads (all V7 heads; the addendum's table
reports binary NCM, continuous NCM, CL2N, TEEN, FeCAM, logistic regression and binary prototype, the rest go to the
JSON only), eval_all and run_rep. Around it:
  * --tune: D-TUNE adapted to 4 base classes (the V7 split, 5 of 35 base types as pseudo-new, cannot be formed):
    leave-one-base-class-out rotation. Each base class b in turn is pseudo-new (one 1-way 5-shot session, as one
    published session), the other 3 are pseudo-base (all their training rows); 5 pseudo-repeats per rotation with
    acquisition-distinct shots from b's TRAINING files (v7_common.shots_acq on tr_az, shots stream at
    rep = 1000 + 5 b + p, never a real trial index); queries = band-validation images of all 4 base classes;
    criterion = pseudo-HA (exact tie credit), mean over the 20 episodes; V7 grids, literature default first, ties to
    the first; SLDA presentation stream ('pseudo', seed, 1, b, p). Ridge / logistic defaults: the V7 base-validation
    closed-set rule (base_val_choice, unchanged). Plain shots only. The npz is read through the V7 KeyGuard (base keys).
  * run: cases 5q in the published fixed order (mstar_common.fixed_order) AND one 6-way 'step' session with the same
    shots (same stream key); for every order-independent head the step scores equal the final 5q session, and run_rep
    saves only step scores, so the step case supplies the final-session score matrices (equality is checked by the
    analysis); R = 10; plain and aug; test_45 placeholder removed from every output.
    SLDA (slda, slda_default, slda_frozen) is NOT order-free (streaming covariance: presentation order and global count);
    its saved *__r*_K5_acq scores are 6-way step scores, not final 5q scores, and are not used by the analysis.
Run: python exp/addendum_mstar/host_mstar.py FEAT --out-dir D --tune --require-freeze
     python exp/addendum_mstar/host_mstar.py FEAT --out-dir D [--aug-shots] --require-freeze"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import mstar_common as mc
import v7_common as vc
import host_baselines_v7 as hb

C = vc.C
N_PSEUDO_REPS, K_PSEUDO, PSEUDO_REP0 = hb.N_PSEUDO_REPS, hb.K_PSEUDO, hb.PSEUDO_REP0
REPORTED = ('ncm', 'ncm_cont', 'cl2n', 'teen', 'teen_default', 'fecam', 'fecam_default', 'logreg', 'logreg_default', 'binproto')


def tune(feat, out_dir, cont=None, argv=None):
    t0 = time.perf_counter()
    meta = json.load(open(feat[:-4] + '.json')); mc.check_meta(meta); seed = meta['seed']; NB = meta['n_base']
    Z = hb.KeyGuard(feat, hb.TUNE_KEYS)
    Ftr, ytr, tr_az, Fva, yva = (Z[k] for k in ('Ftr', 'ytr', 'tr_az', 'Fva', 'yva'))
    assert set(np.unique(ytr)) == set(range(NB)) and yva.max() < NB
    Zc = hb.KeyGuard(cont, hb.TUNE_KEYS_CONT) if cont else None
    Ctr = Zc['Ctr'].astype(np.float64) if Zc else None; Cva = Zc['Cva'].astype(np.float64) if Zc else None
    rot = []
    for b in range(NB):
        pb = [c for c in range(NB) if c != b]
        lab = np.empty(NB, int); lab[pb] = np.arange(len(pb)); lab[b] = len(pb)
        PB, PN = list(range(len(pb))), [len(pb)]
        rb = np.where(np.isin(ytr, pb))[0]; rn = np.where(ytr == b)[0]
        shots = []
        for p in range(N_PSEUDO_REPS):
            sh = vc.shots_acq(np.zeros(len(rn), int), tr_az[rn], seed, PSEUDO_REP0 + 5 * b + p, K_PSEUDO)
            shots.append({PN[0]: [int(rn[i]) for i in sh[0]]})
        rot.append(dict(b=b, pb=pb, lab=lab, PB=PB, PN=PN, rb=rb, shots=shots, yq=lab[yva]))

    def sessions(r, Fsrc):
        out = []
        for p, sh in enumerate(r['shots']):
            idx = np.concatenate([sh[c] for c in r['PN']])
            items = vc.presentation(idx, False, vc.stream('pseudo', seed, 1, r['b'], p), C['N_COPIES'])
            iX = np.asarray(Fsrc[[i for i, _ in items]], np.float64); iy = r['lab'][ytr[[i for i, _ in items]]]
            out.append(hb.Sess(r['PB'] + r['PN'], {c: np.asarray(Fsrc[v], np.float64) for c, v in sh.items()},
                               {c: ('pseudo', r['b'], p, c) for c in r['PN']}, iX, iy))
        return out

    def ctx_of(r, Xsrc, Qva, binary):
        return hb.Ctx(Xsrc[r['rb']], r['lab'][ytr[r['rb']]], r['PB'], NB, {'val': Qva}, binary=binary, seed=seed)

    bin_eps = [(ctx_of(r, Ftr, Fva, True), sessions(r, Ftr), r) for r in rot]
    cont_eps = [(ctx_of(r, Ctr, Cva, False), sessions(r, Ctr), r) for r in rot] if Zc else None

    def crit_of(make, eps):
        v = []
        for ctx, sl, r in eps:
            h = make(ctx)
            for s in sl:
                if hasattr(h, 'reset'):
                    h.reset()
                S = h.scores(s)['val']
                v.append(vc.evaluate(S, r['yq'], r['PB'] + r['PN'], r['PB'], r['PN'], per_class=False)['HA']['exp'])
        return float(np.mean(v)), v

    ctx_full = hb.Ctx(Ftr, ytr, list(range(NB)), NB, {'val': Fva}, binary=True, seed=seed)
    res = {}
    defaults = {'teen': (hb.LIT['teen']['alpha'], hb.LIT['teen']['tau']), 'slda': hb.LIT['slda']['eps'],
                'fecam': hb.LIT['fecam']['gamma'], 'fecam_cont': hb.LIT['fecam']['gamma']}
    for head in ('ridge', 'logreg'):
        d, crit = hb.base_val_choice(ctx_full, yva, head, hb.GRIDS[head])
        defaults[head] = d; res[f'{head}_default_rule'] = dict(grid=hb.GRIDS[head], base_val_closed_set_exp=crit, chosen=d)
    makers = {
        'teen': lambda v: (lambda c: hb.TEEN(c, *v)), 'slda': lambda v: (lambda c: hb.SLDA(c, v, True)),
        'fecam': lambda v: (lambda c: hb.FeCAM(c, v, hb.LIT['fecam']['tukey'])), 'ridge': lambda v: (lambda c: hb.Ridge(c, v)),
        'logreg': lambda v: (lambda c: hb.LogReg(c, v))}
    for head in ('teen', 'slda', 'fecam', 'ridge', 'logreg'):
        grid = [defaults[head]] + [v for v in hb.GRIDS[head] if v != defaults[head]]
        cs = [crit_of(makers[head](v), bin_eps) for v in grid]
        i = hb.choose(grid, [c[0] for c in cs])
        res[head] = dict(grid=grid, pseudo_HA=[c[0] for c in cs], pseudo_HA_per_episode=[c[1] for c in cs],
                         chosen=grid[i], default=defaults[head], chosen_is_default=bool(i == 0))
    keys_cont = None
    if Zc:
        lam_c = hb.LIT['fecam']['tukey'] if Ctr.min() >= 0 else None
        grid = hb.GRIDS['fecam_cont']
        cs = [crit_of(lambda c, v=v: hb.FeCAM(c, v, lam_c), cont_eps) for v in grid]
        i = hb.choose(grid, [c[0] for c in cs])
        res['fecam_cont'] = dict(grid=grid, pseudo_HA=[c[0] for c in cs], pseudo_HA_per_episode=[c[1] for c in cs],
                                 chosen=grid[i], default=defaults['fecam_cont'], chosen_is_default=bool(i == 0), tukey=lam_c)
        keys_cont = sorted(Zc.read)
    assert Z.read <= hb.TUNE_KEYS
    out = dict(protocol=mc.PROTOCOL_TAG, seed=seed, kind='host_tuning',
               features=os.path.relpath(os.path.abspath(feat), vc.REPO), features_meta_sha=meta.get('sha'),
               adaptation='leave-one-base-class-out rotation (4 rotations x 5 pseudo-repeats, 1-way 5-shot pseudo session)',
               rotations=[dict(pseudo_new=r['b'], pseudo_base=r['pb'],
                               shots=[{str(c): v for c, v in s.items()} for s in r['shots']]) for r in rot],
               K=K_PSEUDO, n_pseudo_reps=N_PSEUDO_REPS, pseudo_shot_rep=f'{PSEUDO_REP0} + 5 b + p',
               criterion='pseudo-HA (exact tie credit), mean of 20 episodes', shot_type='plain',
               queries='Fva rows, all 4 base classes', keys_read=sorted(Z.read), keys_read_cont=keys_cont, heads=res,
               chosen={h: res[h]['chosen'] for h in hb.TUNED if h in res}, defaults={h: defaults[h] for h in hb.TUNED})
    path = f'{out_dir}/host_tuning.json'
    vc.atomic_json(path, out)
    vc.write_meta(path, __file__, argv or sys.argv, time.perf_counter() - t0)
    return out


def run(feat, out_dir, aug, R=mc.R_TRIALS, cont=None, tuning=None, stop_after=None, argv=None, threads=8):
    t_start = time.perf_counter()
    tpath = tuning or f'{out_dir}/host_tuning.json'
    tun = json.load(open(tpath)); meta = json.load(open(feat[:-4] + '.json')); mc.check_meta(meta)
    assert tun['seed'] == meta['seed'] and tun['features_meta_sha'] == meta.get('sha'), 'tuning file from other features'
    assert (cont is None) == (tun['keys_read_cont'] is None), 'tuning and run disagree on continuous heads'
    tag = f"host_{'aug' if aug else 'plain'}"
    Z, Zc = mc.with_placeholder(dict(np.load(feat)), dict(np.load(cont)) if cont else None)
    NB, NN = meta['n_base'], meta['n_new']; NC = NB + NN; BASE, NEW = list(range(NB)), list(range(NB, NC))
    for k in ('Ftr', 'Fnp', 'Fte'):
        assert Z[k].dtype == np.uint8 and Z[k].max() <= 1, k
    init_t = {}
    ctxb = hb.Ctx(Z['Ftr'], Z['ytr'], BASE, NC, {'test30': Z['Fte'], 'test45': Z['Fte45']}, binary=True, seed=meta['seed'])
    ctxc = hb.Ctx(Zc['Ctr'], Z['ytr'], BASE, NC, {'test30': Zc['Cte'], 'test45': Zc['Cte45']}, binary=False,
                  seed=meta['seed']) if Zc is not None else None
    heads = hb.build_heads(ctxb, ctxc, meta, tun, aug, 'acq', init_t)
    s0b = hb.Sess(BASE, {}, {}, None, None); s0c = hb.Sess(BASE, {}, {}) if ctxc else None
    ev0, _ = hb.eval_all(heads, s0b, s0c, {'test30': Z['yte'], 'test45': Z['yte45']}, NB, NEW, init_t)
    sess0_ev = {'test30': {n: e['test30'] for n, e in ev0.items()}, 'test45': {n: e['test45'] for n, e in ev0.items()}}
    ck = f'{out_dir}/ckpt'; os.makedirs(ck, exist_ok=True); done_new = 0
    ident = dict(tag=tag, R=R, cases=mc.CASES_HOST, features_sha256=vc.sha256_file(feat), tuning_sha=vc.sha256_file(tpath),
                 cont_sha256=vc.sha256_file(cont) if cont else None, script_sha256=vc.sha256_file(__file__),
                 host_sha256=vc.sha256_file(hb.__file__), common_sha256=vc.sha256_file(mc.__file__))
    idp = f'{ck}/{tag}.inputs.json'
    if os.path.exists(idp):
        if json.load(open(idp)) != json.loads(json.dumps(ident)):
            raise RuntimeError(f'checkpoints in {ck} were made with different inputs; refusing to mix')
    else:
        vc.atomic_json(idp, ident)
    for rep in range(R):
        base = f'{ck}/{tag}.r{rep}'
        if all(vc.validate_output(base + s) for s in ('.json', '_s.npz', '_t.json')):
            continue
        t0 = time.perf_counter()
        with mc.fixed_order():
            rows, scores, timing = hb.run_rep(Z, Zc, meta, heads, rep, mc.CASES_HOST, aug, 'acq', sess0_ev, (mc.K_SHOT,))
        timing['rep_s'] = time.perf_counter() - t0
        rows = mc.strip45(rows)
        for r in rows:
            if r['mode'] == 'seq':
                assert r['order'] == mc.NEW_IDS and len(r['sessions']) == NN + 1
        vc.atomic_npz(base + '_s.npz', **scores); vc.atomic_json(base + '_t.json', timing); vc.atomic_json(base + '.json', rows)
        print(f'[{tag}] trial {rep + 1}/{R} done', flush=True)
        done_new += 1
        if stop_after is not None and done_new >= stop_after:
            return None
    runs, S_all, T_all = [], {}, []
    for rep in range(R):
        base = f'{ck}/{tag}.r{rep}'
        runs += json.load(open(base + '.json')); T_all.append(json.load(open(base + '_t.json')))
        S_all.update(dict(np.load(base + '_s.npz')))
    hp = {'teen': dict(alpha=heads['teen'].alpha, tau=heads['teen'].tau),
          'teen_default': dict(alpha=heads['teen_default'].alpha, tau=heads['teen_default'].tau),
          'fecam': dict(gamma=heads['fecam'].gamma), 'fecam_default': dict(gamma=heads['fecam_default'].gamma),
          'logreg': dict(C=heads['logreg'].C), 'logreg_default': dict(C=heads['logreg_default'].C),
          'binproto': dict(W=int(meta['W_vendor'])), 'slda': dict(eps=heads['slda'].eps), 'ridge': dict(lam=heads['ridge'].lam),
          'ranpac': dict(lam=heads['ranpac'].lam)}
    res = dict(arm=tag, protocol=mc.PROTOCOL_TAG, kind='host',
               config=dict(aug=bool(aug), shot_mode='acq', R=R, cases='5q fixed published order + 6-way step (same shots)',
                           readouts=list(heads), reported=list(REPORTED), heads=hp, primary='ncm', tuning_sha=vc.sha256_file(tpath),
                           features=os.path.relpath(os.path.abspath(feat), vc.REPO), features_meta_sha=meta.get('sha'),
                           continuous=os.path.relpath(os.path.abspath(cont), vc.REPO) if cont else None,
                           test_45_note='not part of the benchmark; placeholder removed',
                           slda_note='SLDA is order-dependent: its saved step scores are 6-way step scores, not final 5q scores; unused'),
               runs=runs)
    out = f'{out_dir}/{tag}.json'
    vc.atomic_npz(f'{out_dir}/{tag}_scores.npz', **S_all)
    vc.atomic_json(f'{out_dir}/{tag}_timing.json', dict(init={k: v for k, v in init_t.items()}, reps=T_all))
    vc.atomic_json(out, res)
    vc.write_meta(out, __file__, argv or sys.argv, time.perf_counter() - t_start, extra=dict(threads=threads))
    print(f'[{tag}] written {out}', flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('features'); ap.add_argument('--out-dir', required=True); ap.add_argument('--tune', action='store_true')
    ap.add_argument('--continuous', default=None); ap.add_argument('--no-continuous', action='store_true')
    ap.add_argument('--aug-shots', action='store_true'); ap.add_argument('--repeats', type=int, default=mc.R_TRIALS)
    ap.add_argument('--threads', type=int, default=8); ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv)
    hb.limit_threads(A.threads)
    if A.require_freeze:
        mc.verify_freeze_m(script=__file__)
    cont = None if A.no_continuous else (A.continuous or os.path.join(os.path.dirname(A.features), 'c_cont.npz'))
    if cont is not None and not os.path.exists(cont):
        raise FileNotFoundError(cont)
    os.makedirs(A.out_dir, exist_ok=True); argv_ = sys.argv if argv is None else argv
    if A.tune:
        tune(A.features, A.out_dir, cont, argv_); print(f'[host] tuning written {A.out_dir}/host_tuning.json', flush=True)
        return 0
    run(A.features, A.out_dir, A.aug_shots, A.repeats, cont, argv=argv_, threads=A.threads)
    return 0


if __name__ == '__main__':
    sys.exit(main())
