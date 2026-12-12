"""P3 (A0) — host tarafi NCM taban cizgisi. FROZEN_PROTOCOL_V2.md.

Emsal: Dennler, van Schaik & Schmuker, Nature Machine Intelligence 6:1451-1453 (2024),
Imam & Cleland'in (ayni dergi, 2020) noromorfik tek-ornek ogrenme iddiasini SIRADAN BIR
TABAN CIZGI YOKLUGU nedeniyle curuttu.

AYNI donuk ikili oznitelikler uzerinde, host CPU'da en-yakin-sinif-ortalamasi.
Ayni bolmeler, ayni k-atis noktalari, ayni tekrar sayisi.
Dogruluk VE duvar-saati suresi raporlanir; sure, 171 ms'lik cip ustu ogrenme iddiasinin
tek anlamli referansidir.

Sonucu ne cikarsa ciksin raporlanir.
"""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida

SHOTS = [1, 2, 5, 10, 20, 'all']
N_TIE_DRAWS = 20

ap = argparse.ArgumentParser()
ap.add_argument('run_dir')
ap.add_argument('--clite', required=True)
ap.add_argument('--repeats', type=int, default=10)
ap.add_argument('--out', required=True)
A = ap.parse_args()

m = json.load(open(A.run_dir + '/manifest.json')); C = m['config']
KN, SEED = C['known'], C['seed']; NC = len(KN)
CE = json.load(open(A.clite))
d = np.load(A.run_dir + '/arrays.npz')
Xtr, ytr, Xte, yte = d['Xtr'], d['ytr'], d['Xte'], d['yte']
dev = akida.devices()[0]


def features(ceil):
    """Cipin urettigi donuk IKILI oznitelikler — cip ustu ogrenicinin gordugunun aynisi."""
    with set_akida_version(AkidaVersion.v1):
        q = load_quantized_model(A.run_dir + '/model_quant.h5')
        L = [l for l in q.layers if l.name == 'spikegen_relu'][0]
        L.max_value_ = tf.constant(ceil, dtype=tf.float32)
        L.step_ = tf.constant(ceil / float(L.levels), dtype=tf.float32)
        ak = convert(q)
    ak.map(dev, hw_only=True); ak.pop_layer(); ak.map(dev, hw_only=True)
    F = lambda X: ak.forward(X).reshape(len(X), -1).astype(np.float32)
    ftr, fte = F(Xtr), F(Xte)
    del ak
    return ftr, fte


def ncm(ftr, ytr_, idx, fte, rng, metric):
    """Sinif ortalamalari + en yakin merkez. Egitim suresi = merkez hesabi."""
    t0 = time.perf_counter()
    mus = np.stack([ftr[idx][ytr_[idx] == c].mean(0) for c in range(NC)])
    if metric == 'cosine':
        mus = mus / np.maximum(np.linalg.norm(mus, axis=1, keepdims=True), 1e-9)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    if metric == 'cosine':
        Z = fte / np.maximum(np.linalg.norm(fte, axis=1, keepdims=True), 1e-9)
        S = Z @ mus.T
    else:                                   # oklid: -||z-mu||^2
        S = -((fte[:, None, :] - mus[None]) ** 2).sum(2)
    infer_s = time.perf_counter() - t1
    ismax = (S == S.max(1, keepdims=True))
    draws = [float(((rng.random(S.shape) * ismax).argmax(1) == yte).mean())
             for _ in range(N_TIE_DRAWS)]
    return {'argmax': float((S.argmax(1) == yte).mean()),
            'tie_random': float(np.mean(draws)),
            'tie_fraction': float((ismax.sum(1) > 1).mean()),
            'fit_s': fit_s, 'infer_s': infer_s, 'n_train': int(len(idx))}


out = {'run': os.path.basename(A.run_dir), 'protocol': 'FROZEN_PROTOCOL_V2 P3 (A0)',
       'n_repeats': A.repeats, 'shots': [str(s) for s in SHOTS], 'arms': {}}
per_cls = {c: np.where(ytr == c)[0] for c in range(NC)}
maxshot = min(len(v) for v in per_cls.values())

for ceil, tag in ((CE['chosen_ceil'], 'clite'), (CE['baseline_ceil'], 'baseline_3.75')):
    ftr, fte = features(ceil)
    occ = float((ftr > 0).sum(1).mean() / ftr.shape[1])
    arm = {'ceil': ceil, 'train_occupancy': occ, 'feature_dim': int(ftr.shape[1]), 'cells': {}}
    for metric in ('cosine', 'euclid'):
        for k in SHOTS:
            if k != 'all' and k > maxshot:
                continue
            accs = []
            for r in range(A.repeats):
                rng = np.random.default_rng(SEED + 7 + r)
                idx = (np.arange(len(ytr)) if k == 'all' else
                       np.concatenate([rng.choice(v, size=k, replace=False)
                                       for v in per_cls.values()]))
                accs.append(ncm(ftr, ytr, idx, fte, rng, metric))
            arm['cells'][f'{metric}_{k}'] = {
                'metric': metric, 'shots': str(k),
                'argmax_mean': float(np.mean([a['argmax'] for a in accs])),
                'argmax_std': float(np.std([a['argmax'] for a in accs], ddof=1)),
                'tie_random_mean': float(np.mean([a['tie_random'] for a in accs])),
                'tie_fraction_mean': float(np.mean([a['tie_fraction'] for a in accs])),
                'fit_ms_mean': float(np.mean([a['fit_s'] for a in accs]) * 1000),
                'infer_ms_mean': float(np.mean([a['infer_s'] for a in accs]) * 1000),
                'n_train': accs[0]['n_train'], 'n_repeats': len(accs)}
    out['arms'][tag] = arm
    print(f"  tavan {ceil} (doluluk {occ*100:.1f}%): "
          f"kosinus 5-atis {arm['cells'].get('cosine_5',{}).get('tie_random_mean',float('nan')):.4f}  "
          f"tam {arm['cells'].get('cosine_all',{}).get('tie_random_mean',float('nan')):.4f}", flush=True)

out['max_shots_available'] = int(maxshot)
json.dump(out, open(A.out, 'w'), indent=1)
print(f"  yazildi: {A.out}", flush=True)
