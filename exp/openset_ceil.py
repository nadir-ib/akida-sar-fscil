"""P1c — yeni tavanda acik-kume metrikleri. KESIFSEL, hipotez testi DEGIL.

PROTOKOL KISITI (FROZEN_PROTOCOL.md K5, birebir):
    "Basarisizlik durumunda: C6 curutulmus kalir ve sonuc NEGATIF olarak yazilir.
     Kurtarma denemesi yapilmaz, protokol yeniden ayarlanmaz."

Dolayisiyla bu betik ON-KAYITLI HIPOTEZI YENIDEN TEST ETMEZ. Acik-kume hipotezi
curutulmus DURUMDA KALIR ve oyle raporlanir.

Bu betigin sordugu soru MEKANIZMA sorusudur (I4):
    "Atesleme buyuklugu ile sinif basina ayirt edicilik arasindaki olculmus bagimlilik
     (r=-0.989, R^2=0.979) kardinalite duzeltilince zayifliyor mu?"

Cikacak her AUROC sayisi KESIFSEL etikettir. Iddiaya donusmesi icin YENI on kayit VE
YENI bolmeler gerekir; mevcut 5-9 tuketildi, 0-4 gelistirme bolmesidir.
"""
import os, sys, json, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
from sklearn.metrics import roc_auc_score
import akida
from akida import FullyConnected, AkidaUnsupervised

ap = argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--clite', required=True)
ap.add_argument('--repeats', type=int, default=5); ap.add_argument('--out', required=True)
A = ap.parse_args()

C = json.load(open(A.run_dir + '/manifest.json'))['config']
KN, NPC, W, SEED, LC = C['known'], C['npc'], C['num_weights'], C['seed'], C['learning_competition']
NC = len(KN)
CE = json.load(open(A.clite))
d = np.load(A.run_dir + '/arrays.npz')
Xtr, ytr, Xte, yte, Xun = d['Xtr'], d['ytr'], d['Xte'], d['yte'], d['Xun']
dev = akida.devices()[0]


def auroc(k, u):
    return float(roc_auc_score(np.r_[np.ones(len(k)), np.zeros(len(u))], np.r_[k, u]))


def fpr95(k, u):
    t = np.quantile(k, 0.05)              # %95 TPR esigi
    return float((u >= t).mean())


def margin(top):
    """V1 K1: goreli marj (top1-top2)/top1."""
    s = np.sort(top, 1)[:, ::-1]
    return np.where(s[:, 0] > 0, (s[:, 0] - s[:, 1]) / np.maximum(s[:, 0], 1e-9), 0.0)


def run(ceil):
    with set_akida_version(AkidaVersion.v1):
        q = load_quantized_model(A.run_dir + '/model_quant.h5')
        L = [l for l in q.layers if l.name == 'spikegen_relu'][0]
        L.max_value_ = tf.constant(ceil, dtype=tf.float32)
        L.step_ = tf.constant(ceil / float(L.levels), dtype=tf.float32)
        ak = convert(q)
    ak.map(dev, hw_only=True); ak.pop_layer(); ak.map(dev, hw_only=True)
    out = {'ceil': ceil, 'reps': []}
    for r in range(A.repeats):
        if len(ak.layers) and ak.layers[-1].name == 'edge':
            ak.pop_layer()
        ak.add(FullyConnected(name='edge', units=NC * NPC, activation=False))
        ak.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC,
                                               learning_competition=LC))
        ak.map(dev, hw_only=True)
        pm = np.random.default_rng(SEED + 7 + r).permutation(len(Xtr))
        ak.fit(Xtr[pm], ytr[pm].astype(np.int32))
        B = lambda X: ak.forward(X).reshape(len(X), NC, NPC).max(2)
        tk, tu = B(Xte), B(Xun)
        mk, mu = margin(tk), margin(tu)
        rk, ru = tk.max(1).astype(float), tu.max(1).astype(float)
        pred = tk.argmax(1)
        # I4'un cekirdegi: sinif basina AUROC ile o sinifin ortalama ham skoru arasindaki bagimlilik
        pc_auroc, pc_raw = [], []
        for c in range(NC):
            m = (yte == c)
            if m.sum() >= 5:
                pc_auroc.append(auroc(mk[m], mu)); pc_raw.append(float(rk[m].mean()))
        rr = float(np.corrcoef(pc_raw, pc_auroc)[0, 1]) if len(pc_auroc) > 2 else float('nan')
        out['reps'].append({
            'auroc_margin': auroc(mk, mu), 'auroc_raw': auroc(rk, ru),
            'fpr95_margin': fpr95(mk, mu), 'closed_argmax': float((pred == yte).mean()),
            'tie_fraction': float(((tk == tk.max(1, keepdims=True)).sum(1) > 1).mean()),
            'corr_rawscore_vs_perclass_auroc': rr,
            'r2': rr ** 2 if rr == rr else float('nan'),
            'perclass_auroc': pc_auroc, 'perclass_rawmean': pc_raw})
    for k in ('auroc_margin', 'auroc_raw', 'fpr95_margin', 'closed_argmax', 'tie_fraction', 'r2'):
        v = [e[k] for e in out['reps'] if e[k] == e[k]]
        out[k + '_mean'] = float(np.mean(v)) if v else float('nan')
    del ak
    return out


res = {'run': os.path.basename(A.run_dir), 'status': 'KESIFSEL — hipotez testi degil',
       'protocol_note': 'FROZEN_PROTOCOL.md K5 kurtarma denemesini yasaklar; '
                        'acik-kume hipotezi CURUTULMUS kalir',
       'n_repeats': A.repeats, 'arms': {}}
for ceil, tag in ((CE['baseline_ceil'], 'baseline_3.75'), (CE['chosen_ceil'], 'clite')):
    a = run(ceil); res['arms'][tag] = a
    print(f"  tavan {ceil:4.2f}  AUROC(marj) {a['auroc_margin_mean']:.4f}  "
          f"AUROC(ham) {a['auroc_raw_mean']:.4f}  FPR@95 {a['fpr95_margin_mean']:.3f}  "
          f"R2(ham-skor vs sinif AUROC) {a['r2_mean']:.3f}", flush=True)
json.dump(res, open(A.out, 'w'), indent=1)
print(f"  yazildi: {A.out}", flush=True)
