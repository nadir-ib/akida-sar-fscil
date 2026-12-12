"""P1 (C-lite) onaylayici kosu — FROZEN_PROTOCOL_V2.md.

Iki asama, KESIN olarak ayri:
  ASAMA S (secim): yalniz EGITIM dilimi okunur. Izgaradan, egitim aktif-bit oranini
                   BrainChip referans dolulugu 0.17'ye en yakin yapan tavan secilir.
  ASAMA E (degerlendirme): secilen tavan VE mevcut 3.75, her biri NREP tekrar.
                   P0: tekrar ortalamasi raporlanir. P0b: baglar rastgele kirilir.

Val ve test, ASAMA S bitmeden HIC okunmaz.
"""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida
from akida import FullyConnected, AkidaUnsupervised

GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.75]   # V2 P1: sabit, genisletilmez
TARGET_OCC = 0.17                              # BrainChip referans vision edge dolulugu
BASELINE_CEIL = 3.75                           # stage1_float.py:29 argparse varsayilani
N_TIE_DRAWS = 20                               # V2 P0b

ap = argparse.ArgumentParser()
ap.add_argument('run_dir')
ap.add_argument('--repeats', type=int, default=5)
ap.add_argument('--out', default=None)
A = ap.parse_args()

m = json.load(open(A.run_dir + '/manifest.json')); C = m['config']
KN, NPC, W, SEED = C['known'], C['npc'], C['num_weights'], C['seed']
LC = C['learning_competition']
d = np.load(A.run_dir + '/arrays.npz')
Xtr, ytr = d['Xtr'], d['ytr']
dev = akida.devices()[0]


def build(ceil):
    """Kuantize modeli yukle, spikegen ikililestirme esigini yeniden hedefle, cipe esle."""
    with set_akida_version(AkidaVersion.v1):
        q = load_quantized_model(A.run_dir + '/model_quant.h5')
        L = [l for l in q.layers if l.name == 'spikegen_relu'][0]
        old = float(L.max_value_.numpy())
        L.max_value_ = tf.constant(ceil, dtype=tf.float32)
        L.step_ = tf.constant(ceil / float(L.levels), dtype=tf.float32)
        ak = convert(q)
    ak.map(dev, hw_only=True)
    thr = float(np.asarray(ak.layers[-2].get_variable('threshold')).mean())
    ak.pop_layer(); ak.map(dev, hw_only=True)
    return ak, old, thr


def train_occupancy(ak):
    """YALNIZ egitim dilimi. Val/test'e dokunulmaz."""
    F = ak.forward(Xtr).reshape(len(Xtr), -1)
    assert set(np.unique(F).tolist()).issubset({0, 1}), f"ikili degil: {np.unique(F)[:8]}"
    bits = (F > 0).sum(1)
    per_cls = [float(bits[ytr == c].mean()) for c in range(len(KN))]
    return {'mean_bits': float(bits.mean()), 'occupancy': float(bits.mean() / F.shape[1]),
            'cv': float(bits.std() / bits.mean()) if bits.mean() > 0 else None,
            'class_mean_bits': per_cls,
            'class_ratio': float(max(per_cls) / max(1e-9, min(per_cls))),
            'frac_below_W': float((bits < W).mean()), 'feature_dim': int(F.shape[1])}


# ---------------- ASAMA S: SECIM (yalniz egitim) ----------------
print(f"[{os.path.basename(A.run_dir)}] ASAMA S — secim, yalniz egitim dilimi", flush=True)
sel = []
for ceil in GRID:
    ak, old, thr = build(ceil)
    occ = train_occupancy(ak)
    occ.update({'ceil': ceil, 'akida_threshold': thr, 'dist_to_target': abs(occ['occupancy'] - TARGET_OCC)})
    sel.append(occ)
    print(f"  tavan {ceil:5.2f}  esik {thr:6.2f}  doluluk {occ['occupancy']*100:5.2f}%  "
          f"CV {occ['cv']:.2f}  sinif orani {occ['class_ratio']:.2f}", flush=True)
    del ak

chosen = min(sel, key=lambda r: r['dist_to_target'])['ceil']
print(f"  -> SECILEN tavan = {chosen} (hedef doluluk {TARGET_OCC*100:.0f}%)", flush=True)

# ---------------- ASAMA E: DEGERLENDIRME ----------------
Xva, yva, Xte, yte = d['Xva'], d['yva'], d['Xte'], d['yte']


def tie_aware(top, y, rng):
    """P0b: argmax (indeks kirma) VE rastgele bag kirma, N_TIE_DRAWS cekilis."""
    mx = top.max(1, keepdims=True)
    ismax = (top == mx)
    draws = [float((( rng.random(top.shape) * ismax ).argmax(1) == y).mean())
             for _ in range(N_TIE_DRAWS)]
    return {'argmax': float((top.argmax(1) == y).mean()),
            'tie_random_mean': float(np.mean(draws)), 'tie_random_std': float(np.std(draws, ddof=1)),
            'tie_fraction': float((ismax.sum(1) > 1).mean()),
            'zero_firing': int((top.max(1) == 0).sum())}


def evaluate(ceil):
    ak, old, thr = build(ceil)
    rng = np.random.default_rng(SEED + 1000)
    out = {'ceil': ceil, 'akida_threshold': thr, 'val': [], 'test': [], 'fit_s': []}
    for r in range(A.repeats):
        if len(ak.layers) and ak.layers[-1].name == 'edge':
            ak.pop_layer()
        ak.add(FullyConnected(name='edge', units=len(KN) * NPC, activation=False))
        ak.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=len(KN),
                                               learning_competition=LC))
        ak.map(dev, hw_only=True)
        pm = np.random.default_rng(SEED + 7 + r).permutation(len(Xtr))
        t0 = time.perf_counter(); ak.fit(Xtr[pm], ytr[pm].astype(np.int32))
        out['fit_s'].append(time.perf_counter() - t0)
        B = lambda X: ak.forward(X).reshape(len(X), len(KN), NPC).max(2)
        out['val'].append(tie_aware(B(Xva), yva, rng))
        out['test'].append(tie_aware(B(Xte), yte, rng))
    for split in ('val', 'test'):
        for k, name in (('argmax', 'argmax'), ('tie_random_mean', 'tie_random'),
                        ('tie_fraction', 'tie_fraction')):
            v = [e[k] for e in out[split]]
            out[f'{split}_{name}_mean'] = float(np.mean(v))
            out[f'{split}_{name}_std'] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    out['zero_firing_mean'] = float(np.mean([e['zero_firing'] for e in out['test']]))
    del ak
    return out

print(f"[{os.path.basename(A.run_dir)}] ASAMA E — degerlendirme, {A.repeats} tekrar", flush=True)
arms = {}
for ceil in sorted({chosen, BASELINE_CEIL}):
    arms[str(ceil)] = evaluate(ceil)
    a = arms[str(ceil)]
    print(f"  tavan {ceil:5.2f}  test(argmax) {a['test_argmax_mean']:.4f}  "
          f"test(bag-rastgele) {a['test_tie_random_mean']:.4f}  "
          f"bag {a['test_tie_fraction_mean']*100:.1f}%  sifir-ates {a['zero_firing_mean']:.0f}", flush=True)

res = {'run': os.path.basename(A.run_dir), 'protocol': 'FROZEN_PROTOCOL_V2 P1',
       'target_occupancy': TARGET_OCC, 'grid': GRID, 'selection': sel,
       'chosen_ceil': chosen, 'baseline_ceil': BASELINE_CEIL,
       'n_repeats': A.repeats, 'n_tie_draws': N_TIE_DRAWS, 'arms': arms,
       'config': {'W': W, 'NPC': NPC, 'LC': LC, 'seed': SEED, 'known': KN}}
out = A.out or (A.run_dir + '/clite.json')
json.dump(res, open(out, 'w'), indent=1)
print(f"  yazildi: {out}", flush=True)
