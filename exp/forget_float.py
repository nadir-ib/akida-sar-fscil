"""P2b-2/3 — Ft-CNN (alt sinir) ve Oracle (ust sinir). Host float, GPU.

AMAC: cip ustu artimli ogrenmenin Acc(base) kaybini (-1.64 puan) literaturun iki standart
referansina baglamak (FCPC 2025 Tablo 5 / DTAC 2026 Tablo 4 duzeni).

TASARIM — KOSUDAN ONCE sabitlendi (FROZEN_PROTOCOL_V2 bu iki tabani tanimlamiyor,
dolayisiyla bu secimler burada, sonuca bakmadan yazildi):
  - Mimari: stage1_float.py ile BIREBIR ayni (relu_max 3.75), 5 cikis logiti
  - Veri: ayni arrays.npz; artirma stage1 ile ayni (+-8 px kaydirma x2 kopya)
  - Taban : 3 taban sinif, tam veri. Val = val diliminin YALNIZ taban siniflari.
            Adam 3e-4, ReduceLROnPlateau(8), EarlyStopping(25, en iyi agirlik), en fazla 120 epoch
            (stage1 ile ayni cizelge)
  - Ft-CNN: tabandan baslayip TUM agi yalniz 2 yeni sinifin 5-atis ornekleriyle ince ayar.
            Duzenlilestirme YOK, tekrar bellegi YOK. 30 epoch, Adam 3e-4. (naif alt sinir)
  - Oracle: SIFIRDAN, taban tam veri + yeni siniflarin AYNI 5-atis ornekleri birlikte.
            Artimli ogrenicinin gordugu verinin aynisi, tek seferde. Val = tum val.
            Taban ile ayni cizelge.
  - Kombinasyon: tum C(5,3)=10. Atis cekilisi: kombinasyon basina 3 tekrar.
  - Metrik: cip ve NCM ile ayni (5-yonlu argmax). Float logitlerde bag pratikte yok.

DUZELTME (29 Eylul, sonuc kullanilmadan once): ilk surumde EarlyStopping stage1 ile birebir
ayniydi ve taban modeli %35.8'de (tek sinif tahmini) birakti. Sebep: 3 sinifli tabanda val
dogrulugu ancak ~28. epoch'tan sonra yukseliyor (BatchNorm istatistikleri oturana kadar);
0. epoch'taki sans eseri tepe (0.412) 25 epoch icinde gecilemeyince EarlyStopping egitilmemis
agirliklari geri yukluyordu. start_from_epoch=30 eklendi. Zayif egitilmis bir taban cizgisi
haksiz bir karsilastirma olurdu; duzeltme bu yuzden zorunlu, ve burada aciklaniyor.
"""
import os, sys, json, time, argparse, itertools
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
for g in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(g, True)
from tensorflow import keras
from tensorflow.keras import layers

SHOTS = 5
ap = argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--repeats', type=int, default=3)
ap.add_argument('--out', required=True)
A = ap.parse_args()
C = json.load(open(A.run_dir + '/manifest.json'))['config']
SEED, NC = C['seed'], len(C['known'])
d = np.load(A.run_dir + '/arrays.npz')
Xtr, ytr, Xva, yva, Xte, yte = d['Xtr'], d['ytr'], d['Xva'], d['yva'], d['Xte'], d['yte']


def shift_aug(X, rng, mx=8):
    o = np.empty_like(X)
    for i in range(len(X)):
        dx, dy = rng.integers(-mx, mx + 1, 2); o[i] = np.roll(np.roll(X[i], dy, 0), dx, 1)
    return o


def augment(X, y, seed):
    r = np.random.default_rng(seed)
    return (np.concatenate([X] + [shift_aug(X, r) for _ in range(2)]).astype('float32'),
            np.concatenate([y] * 3))


def build():
    R = lambda **kw: layers.ReLU(max_value=3.75, **kw)
    m = keras.Sequential([
        keras.Input((128, 128, 1)),
        layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False), layers.BatchNormalization(), R(),
        layers.SeparableConv2D(64, 3, padding='same', use_bias=False), layers.MaxPool2D(padding='same'),
        layers.BatchNormalization(), R(),
        layers.SeparableConv2D(128, 3, padding='same', use_bias=False), layers.MaxPool2D(padding='same'),
        layers.BatchNormalization(), R(),
        layers.SeparableConv2D(256, 3, padding='same', use_bias=False), layers.MaxPool2D(padding='same'),
        layers.BatchNormalization(), R(),
        layers.SeparableConv2D(512, 3, padding='same', use_bias=False), layers.GlobalAvgPool2D(keepdims=True),
        layers.BatchNormalization(), R(),
        layers.SeparableConv2D(512, 3, padding='same', use_bias=False), layers.BatchNormalization(), R(),
        layers.Flatten(), layers.Dense(NC, use_bias=False)])
    m.compile(keras.optimizers.Adam(3e-4),
              keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
    return m


def train_full(m, X, y, Xv, yv):
    cb = [keras.callbacks.ReduceLROnPlateau('val_accuracy', factor=0.5, patience=8, min_lr=1e-5),
          keras.callbacks.EarlyStopping('val_accuracy', patience=25, restore_best_weights=True,
                                        start_from_epoch=30)]
    h = m.fit(X, y, batch_size=32, validation_data=(Xv.astype('float32'), yv),
              epochs=120, verbose=0, callbacks=cb)
    return len(h.history['loss'])


Xte_f = Xte.astype('float32')


def acc(m, classes):
    msk = np.isin(yte, classes)
    p = m.predict(Xte_f[msk], verbose=0).argmax(1)
    return float((p == yte[msk]).mean())


res = []
for BASE in itertools.combinations(range(NC), 3):
    BASE = list(BASE); NEW = [c for c in range(NC) if c not in BASE]
    tf.keras.utils.set_random_seed(SEED)
    ib = np.isin(ytr, BASE); vb = np.isin(yva, BASE)
    Xb, yb = augment(Xtr[ib], ytr[ib], SEED + 1)
    t0 = time.perf_counter()
    base = build(); ep_b = train_full(base, Xb, yb, Xva[vb], yva[vb])
    t_base = time.perf_counter() - t0
    wb = base.get_weights()
    b_full = acc(base, BASE)
    for rep in range(A.repeats):
        rng = np.random.default_rng(SEED + 7 + rep)
        shot = np.concatenate([rng.choice(np.where(ytr == c)[0], SHOTS, replace=False) for c in NEW])
        Xs, ys = augment(Xtr[shot], ytr[shot], SEED + 100 + rep)
        # ---- Ft-CNN: naif ince ayar ----
        ft = build(); ft.set_weights(wb)
        tf.keras.utils.set_random_seed(SEED + rep)
        t0 = time.perf_counter(); ft.fit(Xs, ys, batch_size=32, epochs=30, verbose=0)
        t_ft = time.perf_counter() - t0
        # ---- Oracle: sifirdan, ayni veri birlikte ----
        Xo = np.concatenate([Xb, Xs]); yo = np.concatenate([yb, ys])
        tf.keras.utils.set_random_seed(SEED + rep)
        orc = build(); t0 = time.perf_counter()
        ep_o = train_full(orc, Xo, yo, Xva, yva); t_or = time.perf_counter() - t0
        row = dict(base=BASE, new=NEW, rep=rep, epochs_base=ep_b, epochs_oracle=ep_o,
                   base_before_full=b_full,
                   ft=dict(base_after=acc(ft, BASE), inc=acc(ft, NEW), all=acc(ft, list(range(NC))), t_s=t_ft),
                   oracle=dict(base_after=acc(orc, BASE), inc=acc(orc, NEW), all=acc(orc, list(range(NC))), t_s=t_or),
                   t_base_s=t_base)
        for k in ('ft', 'oracle'):
            a4, a5 = row[k]['base_after'], row[k]['inc']
            row[k]['HA'] = float(2 * a4 * a5 / (a4 + a5)) if (a4 + a5) > 0 else 0.0
        res.append(row)
        keras.backend.clear_session()
    print(f"  taban={BASE}  taban-once {b_full:.3f}  Ft-CNN taban {np.mean([r['ft']['base_after'] for r in res if r['base']==BASE]):.3f}"
          f"  Oracle taban {np.mean([r['oracle']['base_after'] for r in res if r['base']==BASE]):.3f}", flush=True)

json.dump({'run': os.path.basename(A.run_dir), 'protocol': 'P2b-2/3 Ft-CNN + Oracle (host float, GPU)',
           'shots': SHOTS, 'n_repeats': A.repeats, 'runs': res}, open(A.out, 'w'), indent=1)
print(f"  yazildi: {A.out} ({len(res)} satir)", flush=True)
