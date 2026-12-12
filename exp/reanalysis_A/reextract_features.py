"""Reanalysis A (FROZEN_PROTOCOL_V7 §18), stage B: re-extract the V6 binary features under the CPU pin and compare
them bit for bit with the saved V6 feature files.

Faithful copy of the V6 extraction code (exp/extract_features_v6.py, FROZEN_PROTOCOL_V6 md5 61a0221f) with ONE change:
the converted Akida model is NOT mapped to a device (no `akida.devices()`, no `ak.map`), so `ak.forward` runs on the
Akida software backend on the host CPU. No chip, no device call. Everything else (backbone file, ceiling override,
prep/resize, batch size 128, Fnp_aug RNG and roll) is copied verbatim.

Inputs (read only): <run_dir>/arrays.npz + manifest.json (V6 data arrays), <run_dir>/B1ft/model_quant_trunk.h5,
<run_dir>/B0/model_quant.h5, <run_dir>/v6/{clite_choice.json, f_b1_clite.npz, f_b1_1.0.npz, f_b0_clite.npz, occ_b1/, occ_b0/}.
Output: one JSON with per-array equality, number of differing bits, and sha256[:16] of saved vs recomputed.
Usage: reextract_features.py <v6_run_dir> <out_json> [--arrays <alternative arrays dir>]"""
import os, sys, json, time, hashlib, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/exp')
import numpy as np, tensorflow as tf
import novel_data as nd
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida

ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('out')
ap.add_argument('--arrays', help='directory with an alternative arrays.npz/manifest.json (default: run_dir)')
A = ap.parse_args()
R = A.run_dir.rstrip('/'); E = R + '/v6'
D = nd.load(A.arrays or R); NB = len(D['KN'])
sha = lambda v: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16]


def build(backbone, ceil):
    with set_akida_version(AkidaVersion.v1):
        if backbone == 'B1ft':
            q = load_quantized_model(R + '/B1ft/model_quant_trunk.h5'); relu = 'spike_generator/relu'
        else:  # B0f
            q = load_quantized_model(R + '/B0/model_quant.h5'); relu = 'spikegen_relu'
        L = [l for l in q.layers if l.name == relu][0]
        L.max_value_ = tf.constant(ceil, dtype=tf.float32)
        L.step_ = tf.constant(ceil / float(L.levels), dtype=tf.float32)
        CEIL = float(np.array(L.max_value_))
        ak = convert(q)
    if backbone != 'B1ft':
        ak.pop_layer()
    # V6: ak.map(dev, hw_only=True)  <-- deliberately omitted: software backend, no device
    return ak, CEIL


def prep(backbone, X):
    if backbone in ('B0', 'B0f', 'B2'):
        return X
    Y = tf.image.resize(tf.cast(X, tf.float32), (224, 224), method='bilinear')
    Y = tf.repeat(Y, 3, axis=-1) if Y.shape[-1] == 1 else Y
    return np.clip(np.round(Y.numpy()), 0, 255).astype(np.uint8)


def F(ak, backbone, X):
    Z = np.concatenate([ak.forward(prep(backbone, X[i:i + 128])) for i in range(0, len(X), 128)])
    Z = Z.reshape(len(X), -1)
    assert set(np.unique(Z).tolist()) <= {0, 1}, "spike generator output not binary"
    return Z.astype(np.uint8)


def cmp(saved, new):
    same_shape = saved.shape == new.shape
    nd_ = int((saved != new).sum()) if same_shape else None
    return dict(shape=list(saved.shape), equal=bool(same_shape and nd_ == 0), n_diff_elements=nd_,
                sha_saved=sha(saved), sha_recomputed=sha(new))


out = dict(run=R, arrays_source=os.path.abspath(A.arrays or R) + '/arrays.npz', akida=akida.__version__,
           backend='akida software (no device mapped)', files={}, occupancy={})
out['cpu_affinity'] = sorted(os.sched_getaffinity(0))
t0 = time.time()
choice = json.load(open(E + '/clite_choice.json'))
Xte = np.concatenate([D['Xte'], D['Xun']])
for fname, backbone, ceil, aug in (('f_b1_clite', 'B1ft', choice['B1ft'], 4), ('f_b1_1.0', 'B1ft', 1.0, 0),
                                   ('f_b0_clite', 'B0f', choice['B0f'], 0)):
    S = np.load(f'{E}/{fname}.npz'); meta = json.load(open(f'{E}/{fname}.json'))
    ak, CEIL = build(backbone, ceil)
    new = dict(Ftr=F(ak, backbone, D['Xtr']), Fnp=F(ak, backbone, D['Xnp']), Fte=F(ak, backbone, Xte))
    if aug:
        r = np.random.default_rng([D['C']['seed'], 8808]); Xn = D['Xnp']
        a = np.stack([np.stack([np.roll(np.roll(x, r.integers(-8, 9), 0), r.integers(-8, 9), 1) for x in Xn]) for _ in range(aug)], 1)
        new['Fnp_aug'] = F(ak, backbone, a.reshape(-1, *Xn.shape[1:])).reshape(len(Xn), aug, -1)
    labels = dict(ytr=D['ytr'].astype(np.int32), ynp=D['ynp'].astype(np.int32),
                  yte=np.concatenate([D['yte'], D['yun'] + NB]).astype(np.int32))
    rec = {k: cmp(S[k], v) for k, v in {**new, **labels}.items()}
    rec['_keys_saved'] = sorted(S.files); rec['_ceil_saved'] = meta['ceil']; rec['_ceil_recomputed'] = CEIL
    rec['_occupancy_saved'] = meta['occupancy_train']; rec['_occupancy_recomputed'] = float(new['Ftr'].mean())
    rec['_meta_sha_match'] = {k: meta['sha'][k] == rec[k]['sha_recomputed'] for k in meta['sha'] if k in rec}
    rec['_all_equal'] = all(rec[k]['equal'] for k in rec if not k.startswith('_')) and set(S.files) == set(new) | set(labels)
    out['files'][fname] = rec
    print(f"{os.path.basename(R)} {fname}: all_equal={rec['_all_equal']} ({time.time() - t0:.0f}s)", flush=True)
# C-lite occupancy grids (these selected the ceilings)
for sub, backbone in (('occ_b1', 'B1ft'), ('occ_b0', 'B0f')):
    for fn in sorted(os.listdir(f'{E}/{sub}')):
        s = json.load(open(f'{E}/{sub}/{fn}'))
        ak, CEIL = build(backbone, s['ceil'])
        occ = float(F(ak, backbone, D['Xtr']).mean())
        out['occupancy'][f'{sub}/{fn}'] = dict(saved=s['occupancy_train'], recomputed=occ, equal=occ == s['occupancy_train'])
out['occupancy_all_equal'] = all(v['equal'] for v in out['occupancy'].values())
out['all_equal'] = all(v['_all_equal'] for v in out['files'].values()) and out['occupancy_all_equal']
out['seconds'] = time.time() - t0
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
json.dump(out, open(A.out, 'w'), indent=1)
print(f"{os.path.basename(R)} ALL_EQUAL={out['all_equal']} occ_equal={out['occupancy_all_equal']} {out['seconds']:.0f}s", flush=True)
