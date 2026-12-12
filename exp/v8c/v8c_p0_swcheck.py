"""V8-C pre-freeze check P0 (ADDENDUM_V8C.md section 5, rule B0). Host only, no device, no test image.
For V7 fold f: re-extract, in the akida software backend, the features of N 15-degree training/validation images from the
saved V7 backbone (runs_v7/EOC_f{f}/B1ft at the saved C-lite ceiling) and compare them bit for bit with the features that
V7 extracted ON THE AKD1500 (runs_v7/EOC_f{f}/feat/f_clite.npz Ftr/Fva). Reads arrays.npz keys Xtr/Xva only (np.load is
lazy per key; Xte/Xte45 are never loaded). Writes nothing under runs_v7/.
PASS (all folds) supports the software extraction route of V8-C; any differing bit moves V8-C to chip extraction
(decided before the freeze).
Run: python exp/v8c/v8c_p0_swcheck.py --folds 0,...,7 --n 1000 --out docs/paper/evidence/v8c/P0_swcheck.json"""
import os, sys, json, argparse, time
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v7_common as vc
import v7_data as vd

V7 = f'{vc.REPO}/runs_v7'


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--folds', default='0,1,2,3,4,5,6,7'); ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--out', required=True)
    A = ap.parse_args(argv)
    from cnn2snn import convert, set_akida_version, AkidaVersion
    out = dict(check='P0: software backend vs saved V7 AKD1500 features, 15-degree rows only', n_per_fold=A.n, folds={})
    for f in [int(x) for x in A.folds.split(',')]:
        t0 = time.time(); fd = f'{V7}/EOC_f{f}'
        ch = json.load(open(f'{fd}/occ/clite_choice.json'))
        q, L, ceil = vd.load_trunk(f'{fd}/B1ft', ch['chosen_ceil'])
        with set_akida_version(AkidaVersion.v1):
            ak = convert(q)
        assert ak.device is None
        d = np.load(f'{fd}/arrays.npz'); Z = np.load(f'{fd}/feat/f_clite.npz')
        g = np.random.default_rng([2028, 4747, f])
        ntr = min(A.n * 4 // 5, len(Z['Ftr'])); nva = min(A.n - ntr, len(Z['Fva']))
        itr = np.sort(g.choice(len(Z['Ftr']), ntr, replace=False)); iva = np.sort(g.choice(len(Z['Fva']), nva, replace=False))
        X = np.concatenate([d['Xtr'][itr], d['Xva'][iva]]); Fref = np.concatenate([Z['Ftr'][itr], Z['Fva'][iva]])
        t1 = time.perf_counter()
        Fs = np.concatenate([ak.forward(vd.prep_uint8(X[i:i + 128])) for i in range(0, len(X), 128)]).reshape(len(X), -1).astype(np.uint8)
        dt = time.perf_counter() - t1
        rows = (Fs != Fref).any(1)
        out['folds'][str(f)] = dict(ceil=ceil, n_train=int(ntr), n_val=int(nva), n_rows_differing=int(rows.sum()),
                                    n_bits_differing=int((Fs != Fref).sum()), PASS=bool(not rows.any()),
                                    ms_per_img_sw=round(1000 * dt / len(X), 2), wall_s=round(time.time() - t0, 1),
                                    model_sha256=vc.sha256_file(f'{fd}/B1ft/model_quant_trunk.h5'))
        print(f'fold {f}: {int(rows.sum())} of {len(X)} rows differ ({out["folds"][str(f)]["ms_per_img_sw"]} ms/img)', flush=True)
    out['PASS'] = all(v['PASS'] for v in out['folds'].values())
    vc.atomic_json(A.out, out)
    return 0 if out['PASS'] else 4


if __name__ == '__main__':
    sys.exit(main())
