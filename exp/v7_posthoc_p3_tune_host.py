"""ADDENDUM V7-P3, host-head selection on the D-TUNE pseudo-incremental base split (base data only).

P3-1 (symmetry with the rule): TEEN, SLDA, FeCAM, ridge, logistic regression and FeCAM-continuous re-selected on the
V7 grids (the exact grid order of runs_v7/EOC_f*/host/host_tuning.json, default first) by mean pseudo-AUSUC; ties ->
first grid entry (as V7).
P3-4b (grid edges): FeCAM gamma, SLDA epsilon, ridge lambda, FeCAM-continuous gamma and logistic-regression C on
extended grids = V7 grid (default first) followed by every remaining value in ascending order; selected by mean
pseudo-HA (the registered V7 criterion; primary for P3-4b) and by mean pseudo-AUSUC (secondary); ties -> first.
The split and the sessions are those of host_baselines_v7.tune, reproduced line by line; the npz is opened through
host_baselines_v7.KeyGuard(TUNE_KEYS) and (TUNE_KEYS_CONT), so no test array is read. Check: the recomputed pseudo-HA
on the V7 grid must equal host_tuning.json's pseudo_HA (|diff| <= 1e-12) or the script aborts.
Output: docs/paper/evidence/v7_posthoc_p3/select_host.json   (--dry: fold 0, two heads, dry/select_host_dry.json)
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/v7_posthoc_p3_tune_host.py [--dry]"""
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_posthoc_p3_common as pc

hb, vc, vp = pc.hb, pc.vc, pc.vp
P31_HEADS = ['teen', 'slda', 'fecam', 'ridge', 'logreg', 'fecam_cont']
EXT = {'fecam': [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5],
       'fecam_cont': [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5],
       'slda': [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.7, 0.9, 0.99, 1.0],
       'ridge': [1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5, 1e6],
       'logreg': [1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0]}
P34B_HEADS = list(EXT)
THREADS = 4


def as_val(head, v):
    return tuple(v) if head == 'teen' else float(v)


def split(f):
    """host_baselines_v7.tune's split and sessions, verbatim (binary and continuous)."""
    feat = pc.feat_path(f); meta = pc.meta(f); seed = meta['seed']; NB = meta['n_base']
    Z = hb.KeyGuard(feat, hb.TUNE_KEYS)
    Ftr, ytr, tr_az, Fva, yva = (Z[k] for k in ('Ftr', 'ytr', 'tr_az', 'Fva', 'yva'))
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

    def sessions(Fsrc):
        out = []
        for p, sh in enumerate(shots):
            new = {c: np.asarray(Fsrc[v], np.float64) for c, v in sh.items()}
            idx = np.concatenate([sh[c] for c in PN])
            items = vc.presentation(idx, False, vc.stream('pseudo', seed, 1, p), vc.C['N_COPIES'])
            iX = np.asarray(Fsrc[[i for i, _ in items]], np.float64); iy = lab[ytr[[i for i, _ in items]]]
            out.append(hb.Sess(PB + PN, new, {c: ('pseudo', p, c) for c in PN}, iX, iy))
        return out
    Zc = hb.KeyGuard(pc.cont_path(f), hb.TUNE_KEYS_CONT); Ctr, Cva = Zc['Ctr'].astype(np.float64), Zc['Cva'].astype(np.float64)
    d = dict(NB=NB, seed=seed, PB=PB, PN=PN, yq=yq,
             ctx=hb.Ctx(Ftr[rb], lab[ytr[rb]], PB, NB, {'val': Fva}, binary=True, seed=seed), sl=sessions(Ftr),
             cctx=hb.Ctx(Ctr[rb], lab[ytr[rb]], PB, NB, {'val': Cva}, binary=False, seed=seed), slc=sessions(Ctr))
    assert Z.read <= hb.TUNE_KEYS and Zc.read <= hb.TUNE_KEYS_CONT
    d['keys_read'] = sorted(Z.read | Zc.read)
    return d


def head_metrics(d, head, v):
    ctx, sl = (d['cctx'], d['slc']) if head == 'fecam_cont' else (d['ctx'], d['sl'])
    h = pc.make_head(head, ctx, v); reps = []
    nb = len(d['PB'])
    for s in sl:
        if hasattr(h, 'reset'):
            h.reset()
        S = h.scores(s)['val']
        ev = vc.evaluate(S, d['yq'], d['PB'] + d['PN'], d['PB'], d['PN'], per_class=False)
        _, B, N, _ = vp.exact_frontier(S, d['yq'], nb)
        reps.append(dict(HA=ev['HA']['exp'], ausuc=100 * vp.ausuc(B, N), wn=100 * ev['within_new_exp']))
    return {k: float(np.mean([r[k] for r in reps])) for k in reps[0]} | dict(HA_per_rep=[r['HA'] for r in reps])


def first_max(vals):
    best = max(vals); return next(i for i, v in enumerate(vals) if v == best)


def fold_job(args):
    f, heads, dry = args
    pc.limit_threads(THREADS)
    t0 = time.perf_counter(); d = split(f); T = json.load(open(f'{pc.RUNS}/EOC_f{f}/host/host_tuning.json'))
    out = dict(fold=f, keys_read=d['keys_read'], heads={})
    for head in heads:
        v7 = [as_val(head, v) for v in T['heads'][head]['grid']]
        ext = v7 + sorted(set(EXT.get(head, [])) - set(v7)) if head in EXT else v7
        vals = ext if not dry else ext[:2]
        M = {repr(v): head_metrics(d, head, v) for v in vals}
        # reproduction of the V7 tuning record on the V7 grid entries evaluated here
        dev = max(abs(M[repr(v)]['HA'] - float(T['heads'][head]['pseudo_HA'][i])) for i, v in enumerate(v7) if repr(v) in M)
        if dev > 1e-12:
            raise RuntimeError(f'fold {f} {head}: pseudo-HA differs from host_tuning.json by {dev}')
        r = dict(v7_grid=v7, ext_grid=ext if head in EXT else None, metrics=M, repro_max_abs_diff_vs_host_tuning=dev,
                 v7_chosen=as_val(head, T['heads'][head]['chosen']), v7_default=as_val(head, T['heads'][head]['default']))
        g7 = [v for v in v7 if repr(v) in M]
        r['p31_au_choice'] = g7[first_max([M[repr(v)]['ausuc'] for v in g7])]
        if head in EXT:
            ge = [v for v in ext if repr(v) in M]
            r['p34b_ha_choice'] = ge[first_max([M[repr(v)]['HA'] for v in ge])]
            r['p34b_au_choice'] = ge[first_max([M[repr(v)]['ausuc'] for v in ge])]
            r['p34b_ha_choice_on_edge'] = r['p34b_ha_choice'] in (min(ext), max(ext))
            r['p34b_au_choice_on_edge'] = r['p34b_au_choice'] in (min(ext), max(ext))
        out['heads'][head] = r
    out['wall_s'] = time.perf_counter() - t0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); A = ap.parse_args(argv)
    t0 = time.perf_counter()
    heads = sorted(set(P31_HEADS) | set(P34B_HEADS), key=lambda h: (P31_HEADS + P34B_HEADS).index(h))
    if A.dry:
        res = [fold_job((0, ['fecam', 'ridge'], True))]
        pc.write_json(f'{pc.DRY_OUT}/select_host_dry.json', dict(label=pc.LABEL + ' | DRY RUN: code check only', folds=res, env=pc.env_meta()))
        print('dry ok; repro diffs', {h: r['repro_max_abs_diff_vs_host_tuning'] for h, r in res[0]['heads'].items()},
              'wall', round(time.perf_counter() - t0, 1))
        return 0
    with Pool(8) as p:
        res = p.map(fold_job, [(f, heads, False) for f in pc.FOLDS])
    out = dict(label=pc.LABEL + ' | host-head selection on the pseudo-incremental base split (base data only)',
               P31=dict(heads=P31_HEADS, grid='V7 grid of host_tuning.json (default first)', criterion='max mean pseudo-AUSUC, ties -> first'),
               P34b=dict(heads=P34B_HEADS, ext=EXT, criterion_primary='max mean pseudo-HA (registered V7 criterion), ties -> first',
                         criterion_secondary='max mean pseudo-AUSUC, ties -> first'),
               folds={str(r['fold']): r for r in res}, env=pc.env_meta(), runtime_s=time.perf_counter() - t0)
    pc.write_json(f'{pc.OUT}/select_host.json', out)
    print('written', f'{pc.OUT}/select_host.json', 'runtime', round(out['runtime_s']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
