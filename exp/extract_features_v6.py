"""V6 F0.3 — omurgadan ikili spike-uretec ozniteliklerini cipte cikarir ve diske yazar.
Cip ustu ogrenme bundan sonra omurgadan bagimsiz, edge-only modelde yapilir (fscil_chip_v6.py).
B0 (mevcut omurga) yolu; B1/B2 omurgalari ayni cikti bicimini uretecek.
Cikti npz: Ftr/ytr (taban egitim), Fnp/ynp (yeni-sinif havuzu, 0..NN-1), Fte/yte (tum test, yeni = NB+),
hepsi uint8 {0,1}; meta json ayni ada .json."""
import os, sys, json, argparse, hashlib, tempfile
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tensorflow as tf
import novel_data as nd
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida

ap = argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--out', required=True)
ap.add_argument('--backbone', default='B0', choices=['B0', 'B0f', 'B1', 'B1ft', 'B2'],
                help='B0: kosunun omurgasi; B1: satici ImageNet modeli (donuk); B1ft: pt_finetune.py ciktisi; B2: atrnet_pretrain.py ciktisi')
ap.add_argument('--model', help='B1ft/B2 icin model dizini')
ap.add_argument('--train-only', action='store_true', help='yalniz taban egitim dilimi (C-lite doluluk secimi icin); test okunmaz')
ap.add_argument('--aug-np', type=int, default=0, help='F2.2 P1: her yeni-havuz goruntusu icin N adet +-8 px dairesel kaydirilmis kopya (Fnp_aug)')
g = ap.add_mutually_exclusive_group()
g.add_argument('--clite', help='chosen_ceil iceren json'); g.add_argument('--ceil', type=float)
A = ap.parse_args()
B1_H5 = os.path.expanduser('~/.keras/models/akidanet_imagenet_224_alpha_50_edge_iq8_wq4_aq4.h5')

D = nd.load(A.run_dir); NB = len(D['KN'])
dev = akida.devices()[0]
with set_akida_version(AkidaVersion.v1):
    if A.backbone == 'B0':
        assert A.ceil is not None or A.clite, "B0 icin --ceil ya da --clite gerekli"
        q = load_quantized_model(A.run_dir + '/model_quant.h5'); relu = 'spikegen_relu'
    elif A.backbone == 'B1':
        q = load_quantized_model(B1_H5); relu = 'spike_generator/relu'
    elif A.backbone == 'B1ft':
        q = load_quantized_model(A.model + '/model_quant_trunk.h5'); relu = 'spike_generator/relu'
    else:
        q = load_quantized_model(A.model + '/model_quant.h5'); relu = 'spikegen_relu'
    L = [l for l in q.layers if l.name == relu][0]
    if A.ceil is not None or A.clite:
        CEIL = A.ceil if A.ceil is not None else json.load(open(A.clite))['chosen_ceil']
        L.max_value_ = tf.constant(CEIL, dtype=tf.float32)
        L.step_ = tf.constant(CEIL / float(L.levels), dtype=tf.float32)
    CEIL = float(np.array(L.max_value_))
    ak = convert(q)
if A.backbone != 'B1ft':
    ak.pop_layer()                      # siniflandiriciyi at; B1ft zaten spike uretecte kesik
ak.map(dev, hw_only=True)
PASSES = [len(s.passes) for s in ak.sequences]
if A.backbone in ('B0', 'B0f', 'B2'):
    assert PASSES == [1], f"beklenmeyen esleme {PASSES}"


def prep(X):
    if A.backbone in ('B0', 'B0f', 'B2'):
        return X
    Y = tf.image.resize(tf.cast(X, tf.float32), (224, 224), method='bilinear')
    Y = tf.repeat(Y, 3, axis=-1) if Y.shape[-1] == 1 else Y
    return np.clip(np.round(Y.numpy()), 0, 255).astype(np.uint8)


def F(X):
    Z = np.concatenate([ak.forward(prep(X[i:i + 128])) for i in range(0, len(X), 128)])
    Z = Z.reshape(len(X), -1)
    assert set(np.unique(Z).tolist()) <= {0, 1}, "spike uretec ciktisi ikili degil"
    return Z.astype(np.uint8)


if A.train_only:
    Ftr = F(D['Xtr']); r = dict(ceil=CEIL, occupancy_train=float(Ftr.mean()), dim=int(Ftr.shape[1]), passes=PASSES)
    json.dump(r, open(A.out, 'w'), indent=1); print(f"[train-only] tavan {CEIL} doluluk {r['occupancy_train']:.4f}", flush=True); sys.exit(0)
Xte = np.concatenate([D['Xte'], D['Xun']]); yte = np.concatenate([D['yte'], D['yun'] + NB])
out = dict(Ftr=F(D['Xtr']), ytr=D['ytr'].astype(np.int32), Fnp=F(D['Xnp']), ynp=D['ynp'].astype(np.int32),
           Fte=F(Xte), yte=yte.astype(np.int32))
if A.aug_np:
    r = np.random.default_rng([D['C']['seed'], 8808]); Xn = D['Xnp']
    aug = np.stack([np.stack([np.roll(np.roll(x, r.integers(-8, 9), 0), r.integers(-8, 9), 1) for x in Xn]) for _ in range(A.aug_np)], 1)
    out['Fnp_aug'] = F(aug.reshape(-1, *Xn.shape[1:])).reshape(len(Xn), A.aug_np, -1)
meta = dict(run=os.path.basename(A.run_dir.rstrip('/')), backbone=A.backbone, model=A.model, ceil=CEIL, passes=PASSES, n_base=NB, n_novel=len(D['UN']),
            known=D['KN'], unknown=D['UN'], seed=D['C']['seed'], dim=int(out['Ftr'].shape[1]),
            occupancy_train=float(out['Ftr'].mean()), akida=akida.__version__,
            sha={k: hashlib.sha256(v.tobytes()).hexdigest()[:16] for k, v in out.items()})

d = os.path.dirname(os.path.abspath(A.out)); os.makedirs(d, exist_ok=True)
fd, tmp = tempfile.mkstemp(dir=d, suffix='.npz'); os.close(fd)
np.savez_compressed(tmp, **out); os.replace(tmp, A.out)
fd, tmp = tempfile.mkstemp(dir=d, suffix='.json'); os.close(fd)
json.dump(meta, open(tmp, 'w'), indent=1); os.replace(tmp, A.out[:-4] + '.json')
print(f"[{meta['run']}] tavan {CEIL} boyut {meta['dim']} doluluk {meta['occupancy_train']:.4f} "
      f"tr {len(out['Ftr'])} np {len(out['Fnp'])} te {len(out['Fte'])} -> {A.out}", flush=True)
