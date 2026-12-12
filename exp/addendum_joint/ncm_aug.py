"""Addendum (b): host binary NCM(aug) only, on a JOINT slice (exp/addendum_joint/build_slice.py output).
exp/host_baselines_v7.py has no head selector: its main run builds all 17 readouts (RanPAC M = 10,000, logistic refits,
FeCAM, ...) and needs host_tuning.json from --tune. This runner imports and reuses its code unchanged
(Ctx, NCM, Sess, eval_all, run_rep, limit_threads; same shots vc.shots acq, same 5q orders, same presentation streams,
same Fnp_aug copies, same seen-class restriction and exact tie credit) with a head dict that holds only 'ncm'.
run_rep reads heads['logreg'].last; the dict answers that lookup with an object whose .last is None, so no logistic
fit is ever made and no other readout is scored. Output layout and JSON schema = host_baselines_v7 (tag host_aug_ncm).
Nothing here prints an accuracy.
Run: python exp/addendum_joint/ncm_aug.py SLICE/feat/f_clite.npz --out-dir SLICE/host [--repeats 30] [--cases 5s]"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v7_common as vc
import host_baselines_v7 as hb

C = vc.C
TAG = 'host_aug_ncm'


class _NoFit:
    last = None


class NCMOnly(dict):
    """{'ncm': NCM}; any logreg lookup made by host_baselines_v7.run_rep returns a stub with last = None."""
    def __missing__(self, k):
        if k in ('logreg', 'logreg_default'):
            return _NoFit
        raise KeyError(k)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('features'); ap.add_argument('--out-dir', required=True)
    ap.add_argument('--repeats', type=int, default=C['R_PRIMARY']); ap.add_argument('--cases', default='5s')
    ap.add_argument('--threads', type=int, default=8)
    A = ap.parse_args(argv)
    pools = hb.limit_threads(A.threads)
    t_start = time.perf_counter()
    meta = json.load(open(A.features[:-4] + '.json'))
    assert meta['n_base'] == C['N_BASE'] and meta['n_new'] == C['N_NEW'], meta
    Z = dict(np.load(A.features))
    NB, NN = meta['n_base'], meta['n_new']; NC = NB + NN; BASE, NEW = list(range(NB)), list(range(NB, NC))
    for k in ('Ftr', 'Fnp', 'Fte', 'Fte45'):
        assert Z[k].dtype == np.uint8 and Z[k].max() <= 1, k
    queries = {'test30': Z['Fte'], 'test45': Z['Fte45']}
    ys = {'test30': Z['yte'], 'test45': Z['yte45']}
    init_t = {}
    ctxb = hb.Ctx(Z['Ftr'], Z['ytr'], BASE, NC, queries, binary=True, seed=meta['seed'])
    heads = NCMOnly(ncm=hb.NCM(ctxb))
    ev0, _ = hb.eval_all(heads, hb.Sess(BASE, {}, {}, None, None), None, ys, NB, NEW, init_t)
    sess0_ev = {'test30': {n: e['test30'] for n, e in ev0.items()}, 'test45': {n: e['test45'] for n, e in ev0.items()}}
    os.makedirs(A.out_dir, exist_ok=True); ck = f'{A.out_dir}/ckpt'; os.makedirs(ck, exist_ok=True)
    ident = dict(tag=TAG, R=A.repeats, cases=A.cases, features_sha256=vc.sha256_file(A.features),
                 script_sha256=vc.sha256_file(__file__), host_baselines_sha256=vc.sha256_file(hb.__file__))
    idp = f'{ck}/{TAG}.inputs.json'
    if os.path.exists(idp) and json.load(open(idp)) != json.loads(json.dumps(ident)):
        raise RuntimeError(f'checkpoints in {ck} were made with different inputs; refusing to mix ({idp})')
    vc.atomic_json(idp, ident)
    cases = hb.parse_cases(A.cases)
    for rep in range(A.repeats):
        base = f'{ck}/{TAG}.r{rep}'
        if all(vc.validate_output(base + s) for s in ('.json', '_s.npz', '_t.json')):
            continue
        t0 = time.perf_counter()
        rows, scores, timing = hb.run_rep(Z, None, meta, heads, rep, cases, True, 'acq', sess0_ev, (5, 10))
        timing['rep_s'] = time.perf_counter() - t0
        vc.atomic_npz(base + '_s.npz', **scores); vc.atomic_json(base + '_t.json', timing); vc.atomic_json(base + '.json', rows)
        print(f'[{TAG}] rep {rep + 1}/{A.repeats} done', flush=True)
    runs, S_all, T_all = [], {}, []
    for rep in range(A.repeats):
        base = f'{ck}/{TAG}.r{rep}'
        runs += json.load(open(base + '.json')); T_all.append(json.load(open(base + '_t.json')))
        S_all.update(dict(np.load(base + '_s.npz')))
    res = dict(arm=TAG, fold=meta.get('fold'), kind='host',
               config=dict(aug=True, shot_mode='acq', R=A.repeats, cases=A.cases, readouts=['ncm'], primary='ncm',
                           heads={'ncm': 'cosine to class means of the raw binary features (host_baselines_v7.NCM)'},
                           features=os.path.relpath(os.path.abspath(A.features), vc.REPO), features_meta_sha=meta.get('sha'),
                           test45=meta.get('test45'), label=meta.get('label'), standin=meta.get('standin')),
               runs=runs)
    out = f'{A.out_dir}/{TAG}.json'
    vc.atomic_npz(f'{A.out_dir}/{TAG}_scores.npz', **S_all)
    vc.atomic_json(f'{A.out_dir}/{TAG}_timing.json', dict(init=init_t, reps=T_all))
    vc.atomic_json(out, res)
    vc.write_meta(out, __file__, sys.argv if argv is None else argv, time.perf_counter() - t_start,
                  extra=dict(threads=A.threads, thread_pools=pools, host_baselines_sha256=ident['host_baselines_sha256']))
    print(f'[{TAG}] written {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
