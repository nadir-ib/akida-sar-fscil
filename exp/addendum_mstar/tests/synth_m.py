"""Synthetic inputs for the addendum V7-M tests (never real data):
  tree(root)  : an MSTAR-like SOC_50classes tree (10 types, suffixes as mstar_data.py, random 128x128 tif + 17 deg xml
                for train; 15 deg tif only for test) with small counts; returns the matching `expect` dict.
  feats(path) : f_clite.npz / .json (+ c_cont.npz) in the V7 schema for 4 base + 6 new classes (>= 1,000 test rows).
  FakeAkida   : a deterministic stand-in for the akida learning layer (fit / forward / predict_classes / variables), used
                to patch fscil_chip_v7.build so that the driver logic runs without importing akida or touching a device."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import numpy as np
import mstar_common as mc
import v7_common as vc

XML = """<?xml version="1.0" encoding="utf-8"?>
<annotation><filename>{f}</filename><object><type>{c}</type></object>
<sensor><depression_angle>{dep}°</depression_angle><target_azimuth_angle> {az}°</target_azimuth_angle></sensor></annotation>"""


def tree(root, n_train=None, n_test=12, seed=0, dup_test_of_train=False):
    from PIL import Image
    r = np.random.default_rng(seed); expect = {}
    n_train = n_train or {c: (60 if i < 4 else 30) for i, (c, _) in enumerate(mc.BASE + mc.NOVEL)}
    for c, suf in mc.BASE + mc.NOVEL:
        for split in ('train', 'test'):
            os.makedirs(f'{root}/{split}/{c}', exist_ok=True)
        azs = np.sort(r.choice(360, n_train[c], replace=False)); first = None
        for i, az in enumerate(azs):
            f = f'HB{10000 + i:05d}.{suf}.tif'; im = r.integers(0, 256, (128, 128), dtype=np.uint8)
            first = im if first is None else first
            Image.fromarray(im).save(f'{root}/train/{c}/{f}')
            open(f'{root}/train/{c}/{f[:-4]}.xml', 'w').write(XML.format(f=f, c=c, dep=17, az=int(az)))
        for i in range(n_test):
            f = f'HB{20000 + i:05d}.{suf}.tif'
            im = first if (dup_test_of_train and i == 0 and c == mc.BASE[0][0]) else r.integers(0, 256, (128, 128), dtype=np.uint8)
            Image.fromarray(im).save(f'{root}/test/{c}/{f}')
        open(f'{root}/train/{c}/HB99999.999.tif', 'w').close()       # other serial: must be ignored by suffix filter
        expect[c] = (n_train[c], n_test)
    return expect


def feats(path, dim=256, n_tr=60, n_va=15, n_pool=80, n_te=110, gen_seed=3, seed=mc.SEED_M, cont=True):
    r = np.random.default_rng(gen_seed); NB, NN, NC = mc.NB, mc.NN, mc.NC
    sup = (r.random((3, dim)) < 0.25).astype(np.uint8); proto = np.empty((NC, dim), np.uint8)
    for c in range(NC):
        m_ = r.random(dim) < 0.35; proto[c] = np.where(m_, (r.random(dim) < 0.25).astype(np.uint8), sup[c % 3])

    def noisy(c, n, d=0.3, a=0.03):
        Z = np.repeat(proto[c][None], n, 0)
        Z = np.where(r.random(Z.shape) < d, 0, Z); Z = np.where(r.random(Z.shape) < a, 1, Z)
        return Z.astype(np.uint8)
    Ftr = np.concatenate([noisy(c, n_tr, 0.2, 0.01) for c in range(NB)]); ytr = np.repeat(np.arange(NB), n_tr).astype(np.int32)
    Fva = np.concatenate([noisy(c, n_va) for c in range(NB)]); yva = np.repeat(np.arange(NB), n_va).astype(np.int32)
    Fnp = np.concatenate([noisy(NB + c, n_pool, 0.2, 0.01) for c in range(NN)]); ynp = np.repeat(np.arange(NN), n_pool).astype(np.int32)
    pool_az = np.concatenate([r.choice(360, n_pool, replace=False) for _ in range(NN)]).astype(np.int32)
    Fnp_aug = np.stack([np.where(r.random(Fnp.shape) < 0.05, 1 - Fnp, Fnp) for _ in range(4)], 1).astype(np.uint8)
    Fte = np.concatenate([noisy(c, n_te) for c in range(NC)]); yte = np.repeat(np.arange(NC), n_te).astype(np.int32)
    tr_az = np.concatenate([r.choice(360, n_tr, replace=False) for _ in range(NB)]).astype(np.int32)
    va_az = r.choice(360, len(Fva)).astype(np.int32)
    arr = dict(Ftr=Ftr, ytr=ytr, tr_az=tr_az, Fva=Fva, yva=yva, va_az=va_az, Fnp=Fnp, ynp=ynp, pool_az=pool_az,
               Fnp_aug=Fnp_aug, Fte=Fte, yte=yte)
    assert len(Fte) >= vc.C['N_CHIP_CHECK']
    vc.atomic_npz(path, **arr)
    meta = dict(synthetic=True, fold=None, kind='mstar', seed=seed, n_base=NB, n_new=NN, dim=dim, ceil=None,
                W_vendor=vc.vendor_w(Ftr), base_types=[c for c, _ in mc.BASE], new_types=[c for c, _ in mc.NOVEL],
                sha={k: vc.sha_array(v) for k, v in arr.items()})
    vc.atomic_json(path[:-4] + '.json', meta)
    if cont:
        g = lambda F: (F.astype(np.float32) * 0.8 + r.random(F.shape).astype(np.float32) * 0.4).astype(np.float16)
        vc.atomic_npz(os.path.join(os.path.dirname(path), 'c_cont.npz'), Ctr=g(Ftr), Cva=g(Fva), Cnp=g(Fnp),
                      Cnp_aug=g(Fnp_aug.reshape(-1, dim)).reshape(Fnp_aug.shape), Cte=g(Fte))
    return path


class _Layer:
    def __init__(self, w0):
        self.W = np.asarray(w0, np.int8).copy(); self.TL = np.zeros(self.W.shape[-1], np.int32)

    def get_variable(self, name):
        return self.W.copy() if name == 'weights' else self.TL.copy()


class FakeModel:
    """Deterministic winner-take-all stand-in: the best unit of the sample's class (first index) takes the sample's
    first Wn active bits. Not the akida rule; only for plumbing tests."""
    def __init__(self, DIM, U, Wn, NC, w0):
        self.DIM, self.U, self.Wn, self.NC = DIM, U, Wn, NC; self.NPC = U // NC; self.layers = [_Layer(w0)]

    def _W(self):
        return self.layers[-1].W.reshape(self.DIM, self.U)

    def fit(self, X4, y):
        X = np.asarray(X4).reshape(len(X4), self.DIM); W = self._W()
        for x, c in zip(X, np.asarray(y)):
            u0 = int(c) * self.NPC; P = x.astype(np.int64) @ W[:, u0:u0 + self.NPC]
            u = u0 + int(np.argmax(P)); on = np.where(x > 0)[0][:self.Wn]
            W[:, u] = 0; W[on, u] = 1; self.layers[-1].TL[u] += 1

    def forward(self, X4):
        X = np.asarray(X4).reshape(len(X4), self.DIM)
        return (X.astype(np.int64) @ self._W().astype(np.int64)).reshape(len(X), 1, 1, self.U)

    def predict_classes(self, X4, num_classes):
        P = self.forward(X4).reshape(len(X4), num_classes, self.U // num_classes).max(2)
        return P.argmax(1)


def fake_build(backend, DIM, U, W, NC, w0, eps, dev=None):
    m = FakeModel(DIM, U, W, NC, w0)
    opt = dict(initial_plasticity=1.0, min_plasticity=vc.C['OPT_DEFAULTS']['min_plasticity'], plasticity_decay=0.25,
               learning_competition=vc.C['LC'])
    return m, opt
