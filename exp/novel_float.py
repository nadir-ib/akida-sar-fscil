"""P6 — Ft-CNN (alt sinir) ve Oracle (ust sinir), gercekten gorulmemis siniflar.
FROZEN_PROTOCOL_V3_P6.md. Atislar novel_data.shots() ile cip/NCM ile BIREBIR ayni.
  Ft-CNN : model_float.h5 (yalniz 5 bilinen sinifla egitilmis) -> cikis 10'a genisletilir
           (ilk 5 sutun korunur) -> TUM ag yalniz yeni-sinif atislariyla 30 epoch. K = 1, 5, 10.
  Oracle : sifirdan 10 sinif, bilinen tam veri + ayni yeni-sinif atislari birlikte. K = 5.
           stage1 cizelgesi + start_from_epoch=30 (forget_float.py DUZELTME notu). Val = bilinen val.
CPU'da kosar (GPU'da TF bu makinede segfault veriyor, 29 Eylul)."""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import novel_data as nd

ap = argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--repeats', type=int, default=3)
ap.add_argument('--out', required=True)
A = ap.parse_args()
D = nd.load(A.run_dir); SEED = D['C']['seed']
NB, NN = len(D['KN']), len(D['UN']); NC = NB + NN
BASE, NOVEL = list(range(NB)), list(range(NB, NC))
Xte_all = np.concatenate([D['Xte'], D['Xun']]).astype('float32')
yte_all = np.concatenate([D['yte'], D['yun'] + NB])


def shift_aug(X, rng, mx=8):
    o = np.empty_like(X)
    for i in range(len(X)):
        dx, dy = rng.integers(-mx, mx + 1, 2); o[i] = np.roll(np.roll(X[i], dy, 0), dx, 1)
    return o


def augment(X, y, seed):
    r = np.random.default_rng(seed)
    return (np.concatenate([X] + [shift_aug(X, r) for _ in range(2)]).astype('float32'), np.concatenate([y] * 3))


def build(n):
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
        layers.Flatten(), layers.Dense(n, use_bias=False)])
    m.compile(keras.optimizers.Adam(3e-4), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
    return m


def evaluate(m):
    P = m.predict(Xte_all, verbose=0)
    out = {}
    for name, cls in (('base', BASE), ('novel', NOVEL), ('all', BASE + NOVEL)):
        msk = np.isin(yte_all, cls); out[name] = float((P[msk].argmax(1) == yte_all[msk]).mean())
    b, n = out['base'], out['novel']; out['HA'] = float(2 * b * n / (b + n)) if b + n > 0 else 0.0
    return out


src = keras.models.load_model(A.run_dir + '/model_float.h5', compile=False)
assert src.layers[-1].get_weights()[0].shape[-1] == NB, "model_float.h5 5 cikisli degil"
print(f"[{os.path.basename(A.run_dir)}] model_float.h5 yuklendi", flush=True)


def expanded():
    m = build(NC)
    for ls, lt in zip(src.layers[:-1], m.layers[:-1]):
        lt.set_weights(ls.get_weights())
    Wsrc = src.layers[-1].get_weights()[0]; Wt = m.layers[-1].get_weights()[0].copy()
    Wt[:, :NB] = Wsrc; m.layers[-1].set_weights([Wt])
    return m


chk = expanded(); pre = evaluate(chk)
print(f"  genisletilmis model (ince ayar oncesi): taban {pre['base']:.3f} yeni {pre['novel']:.3f}", flush=True)
del chk

Xb, yb = augment(D['Xtr'], D['ytr'], SEED + 1)
res = {'pre_finetune': pre, 'ft': [], 'oracle': []}
for rep in range(A.repeats):
    for K in (1, 5, 10):
        sh = nd.shots(D['ynp'], SEED, rep, K)
        idx = np.concatenate([sh[c] for c in sorted(sh)])
        Xs, ys = augment(D['Xnp'][idx], D['ynp'][idx] + NB, SEED + 100 + rep * 10 + K)
        tf.keras.utils.set_random_seed(SEED + rep)
        ft = expanded(); t0 = time.perf_counter()
        ft.fit(Xs, ys, batch_size=32, epochs=30, verbose=0)
        r = evaluate(ft); r.update(rep=rep, K=K, t_s=time.perf_counter() - t0); res['ft'].append(r)
        print(f"  rep{rep} K={K:2d} Ft-CNN  taban {r['base']:.3f} yeni {r['novel']:.3f} HA {r['HA']:.3f}", flush=True)
        keras.backend.clear_session()
        if K == 5:
            tf.keras.utils.set_random_seed(SEED + rep)
            orc = build(NC)
            cb = [keras.callbacks.ReduceLROnPlateau('val_accuracy', factor=0.5, patience=8, min_lr=1e-5),
                  keras.callbacks.EarlyStopping('val_accuracy', patience=25, restore_best_weights=True,
                                                start_from_epoch=30)]
            t0 = time.perf_counter()
            h = orc.fit(np.concatenate([Xb, Xs]), np.concatenate([yb, ys]), batch_size=32,
                        validation_data=(D['Xva'].astype('float32'), D['yva']), epochs=120, verbose=0, callbacks=cb)
            r = evaluate(orc); r.update(rep=rep, K=K, epochs=len(h.history['loss']), t_s=time.perf_counter() - t0)
            res['oracle'].append(r)
            print(f"  rep{rep} K= 5 Oracle  taban {r['base']:.3f} yeni {r['novel']:.3f} HA {r['HA']:.3f}", flush=True)
            keras.backend.clear_session()

json.dump({'run': os.path.basename(A.run_dir), 'protocol': 'FROZEN_PROTOCOL_V3_P6 (md5 4b0bf69c)',
           'n_repeats': A.repeats, **res}, open(A.out, 'w'), indent=1)
print(f"  yazildi: {A.out}", flush=True)
