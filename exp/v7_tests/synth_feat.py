"""Synthetic feature files in the f_clite.npz shape of V7_SCHEMA (tests and smoke runs only; never real data).
Classes share 8 super-prototypes so that the task is hard (accuracy well below 100%)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import v7_common as vc


def make(path, n_tr=40, n_va=10, n_pool=200, n_te=30, n_te45=10, dim=2048, drop=0.35, add=0.03, fold=0, seed=20270, gen_seed=1, mix=0.3):
    r = np.random.default_rng(gen_seed); NB, NN = 35, 5; NC = NB + NN
    sup = (r.random((8, dim)) < 0.2).astype(np.uint8); proto = np.empty((NC, dim), np.uint8)
    for c in range(NC):
        m_ = r.random(dim) < mix; proto[c] = np.where(m_, (r.random(dim) < 0.2).astype(np.uint8), sup[c % 8])

    def noisy(c, n, d=drop, a=add):
        Z = np.repeat(proto[c][None], n, 0)
        Z = np.where(r.random(Z.shape) < d, 0, Z); Z = np.where(r.random(Z.shape) < a, 1, Z)
        return Z.astype(np.uint8)
    Ftr = np.concatenate([noisy(c, n_tr, 0.2, 0.01) for c in range(NB)]); ytr = np.repeat(np.arange(NB), n_tr).astype(np.int32)
    Fva = np.concatenate([noisy(c, n_va) for c in range(NB)]); yva = np.repeat(np.arange(NB), n_va).astype(np.int32)
    Fnp = np.concatenate([noisy(NB + c, n_pool, 0.2, 0.01) for c in range(NN)]); ynp = np.repeat(np.arange(NN), n_pool).astype(np.int32)
    pool_az = np.concatenate([r.choice(np.arange(0, 360, 5), n_pool) for _ in range(NN)]).astype(np.int32)
    Fnp_aug = np.stack([np.where(r.random(Fnp.shape) < 0.05, 1 - Fnp, Fnp) for _ in range(4)], 1).astype(np.uint8)
    Fte = np.concatenate([noisy(c, n_te) for c in range(NC)]); yte = np.repeat(np.arange(NC), n_te).astype(np.int32)
    Fte45 = np.concatenate([noisy(c, n_te45, 0.45, 0.04) for c in range(NC)]); yte45 = np.repeat(np.arange(NC), n_te45).astype(np.int32)
    tr_az = r.choice(np.arange(0, 360, 5), len(Ftr)).astype(np.int32); va_az = r.choice(np.arange(0, 360, 5), len(Fva)).astype(np.int32)
    arr = dict(Ftr=Ftr, ytr=ytr, tr_az=tr_az, Fva=Fva, yva=yva, va_az=va_az, Fnp=Fnp, ynp=ynp, pool_az=pool_az, Fnp_aug=Fnp_aug,
               Fte=Fte, yte=yte, Fte45=Fte45, yte45=yte45)
    if len(Fte) < vc.C['N_CHIP_CHECK']:
        raise ValueError('need at least 1000 test_30 rows for the chip check subset')
    vc.atomic_npz(path, **arr)
    meta = dict(synthetic=True, fold=fold, seed=seed, n_base=NB, n_new=NN, dim=dim, ceil=None, W_vendor=vc.vendor_w(Ftr),
                base_types=[f'B{i}' for i in range(NB)], new_types=[f'N{i}' for i in range(NN)], passes=None,
                sha={k: vc.sha_array(v) for k, v in arr.items()})
    vc.atomic_json(path[:-4] + '.json', meta)
    return path


if __name__ == '__main__':
    print(make(sys.argv[1]))


def make_cont(feat_path, out_path, gen_seed=2):
    """Continuous stand-in (float16) for c_cont.npz: features + noise, same row order."""
    Z = np.load(feat_path); r = np.random.default_rng(gen_seed)
    f = lambda A: (A.astype(np.float32) * 0.6 + 0.25 * r.standard_normal(A.shape)).astype(np.float16)
    vc.atomic_npz(out_path, Ctr=f(Z['Ftr']), Cva=f(Z['Fva']), Cnp=f(Z['Fnp']), Cnp_aug=f(Z['Fnp_aug']), Cte=f(Z['Fte']), Cte45=f(Z['Fte45']))
    return out_path
