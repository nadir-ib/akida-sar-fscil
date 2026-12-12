"""KESIFSEL teshis: B1 (ImageNet AkidaNet-0.5-edge) zayifligi omurga ozniteliklerinden mi, 1-bit spike
ureteceden mi? SAMPLE dev 0/1/2, CPU, nicemli keras modeli; 'separable_13/relu' (512, 4-bit) ve
'spike_generator/relu' (2048, 1-bit, tavan 1.0) ciktilarinda host NCM, K=5 step, 10 tekrar."""
import os, sys, json
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ['TRACKER_SKIP_DEVICE'] = '1'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, tensorflow as tf
import novel_data as nd
from cnn2snn import load_quantized_model, set_akida_version, AkidaVersion
from tensorflow import keras
RUNS = {0: 'runs/20260918_000019_A1_s0', 1: 'runs/20260918_000247_A1_s1', 2: 'runs/20260918_000500_A1_s2'}
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(os.path.expanduser('~/.keras/models/akidanet_imagenet_224_alpha_50_edge_iq8_wq4_aq4.h5'))
E1 = keras.Model(q.input, [q.get_layer('separable_13/relu').output, q.get_layer('spike_generator/relu').output])
prep = lambda X: tf.repeat(tf.image.resize(tf.cast(X, tf.float32), (224, 224)), 3, -1).numpy().round().clip(0, 255)
nz = lambda M: M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9)
def feats(X):
    a, b = zip(*[E1.predict(prep(X[i:i+64]), verbose=0) for i in range(0, len(X), 64)])
    return np.concatenate(a).reshape(len(X), -1), np.concatenate(b).reshape(len(X), -1)
out = {}
for s, run in RUNS.items():
    D = nd.load(run); NB = 5
    Xte = np.concatenate([D['Xte'], D['Xun']]); yte = np.concatenate([D['yte'], D['yun'] + NB])
    Ftr, Fnp, Fte = feats(D['Xtr']), feats(D['Xnp']), feats(Xte)
    for j, name in enumerate(('gap512_4bit', 'spikegen2048_1bit')):
        acc = []
        for rep in range(10):
            M = np.zeros((10, Ftr[j].shape[1]))
            for c in range(NB): M[c] = Ftr[j][D['ytr'] == c].mean(0)
            for c, idx in nd.shots(D['ynp'], D['C']['seed'], rep, 5).items(): M[NB + c] = Fnp[j][idx].mean(0)
            P = (nz(Fte[j]) @ nz(M).T).argmax(1)
            acc.append([(P == yte).mean(), (P[yte < NB] == yte[yte < NB]).mean(), (P[yte >= NB] == yte[yte >= NB]).mean()])
        out.setdefault(name, {})[f's{s}'] = dict(zip(('all', 'base', 'novel'), np.mean(acc, 0).round(4).tolist()))
        out[name][f's{s}']['occupancy_or_mean'] = float((Ftr[j] > 0).mean())
for k, v in out.items():
    print(k, {m: round(100 * np.mean([v[s][m] for s in v]), 1) for m in ('all', 'base', 'novel')}, 'dolu', round(np.mean([v[s]['occupancy_or_mean'] for s in v]), 3))
json.dump(out, open('docs/paper/evidence/exploratory_v6/b1_diag.json', 'w'), indent=1)
