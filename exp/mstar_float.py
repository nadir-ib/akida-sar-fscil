"""V6 §4 MSTAR baglam kollari (FROZEN_PROTOCOL_V6, md5 61a0221f): Ft-CNN (alt sinir) ve Oracle (ust sinir).
novel_float.py (P6) duzeni; omurga = <run_dir>/B0/model_float.h5 (taban 4 sinif, V4 egitim kodu).
  Ft-CNN : cikis 10'a genisletilir (taban sutunlari korunur); oturumlar SABIT sirayla (FCPC Tablo 1), her oturumda
           TUM ag yalniz o oturumun 5 atisi (x3 kaydirma) ile 30 epoch; her oturumdan sonra A_t (gorulen siniflar).
  Oracle : sifirdan 10 sinif; taban tam veri + 6 oturumun TUM atislari birlikte; yalniz son oturum (A_7) raporlanir.
           Val = taban val (azimut bandi). stage1 cizelgesi + start_from_epoch=30.
Atislar novel_data.shots (cip kollariyla ayni); T = 10 deneme. CPU."""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tensorflow as tf
from tensorflow import keras
import novel_data as nd
from tensorflow.keras import layers

# --- novel_float.py'den BIREBIR kopya (modulun ana korumasi yok, import edilemez) ---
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



ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--trials', type=int, default=10)
ap.add_argument('--out', required=True); ap.add_argument('--no-oracle', action='store_true')
A = ap.parse_args()
D = nd.load(A.run_dir); SEED = D['C']['seed']; NB, NN = len(D['KN']), len(D['UN']); NC = NB + NN
Xte = np.concatenate([D['Xte'], D['Xun']]).astype('float32'); yte = np.concatenate([D['yte'], D['yun'] + NB])
src = keras.models.load_model(A.run_dir + '/B0/model_float.h5', compile=False)


def acc_seen(m, seen):
    msk = np.isin(yte, seen); P = m.predict(Xte[msk], verbose=0)[:, :max(seen) + 1]; y = yte[msk]
    a = float((P.argmax(1) == y).mean()); b = float((P.argmax(1)[y < NB] == y[y < NB]).mean())
    n = float((P.argmax(1)[y >= NB] == y[y >= NB]).mean()) if (y >= NB).any() else None
    return dict(all=a, base=b, novel=n)


def expanded():
    m = build(NC)
    for ls, lt in zip(src.layers[:-1], m.layers[:-1]): lt.set_weights(ls.get_weights())
    Wt = m.layers[-1].get_weights()[0].copy(); Wt[:, :NB] = src.layers[-1].get_weights()[0]; m.layers[-1].set_weights([Wt])
    return m


res = {'ft': [], 'oracle': []}
Xb, yb = augment(D['Xtr'], D['ytr'], SEED + 1)
for t in range(A.trials):
    sh = nd.shots(D['ynp'], SEED, t, 5)
    tf.keras.utils.set_random_seed(SEED + t); m = expanded(); sess = [acc_seen(m, list(range(NB)))]
    for i in range(NN):
        Xs, ys = augment(D['Xnp'][sh[i]], np.full(len(sh[i]), NB + i), SEED + 100 + t * 10 + i)
        m.fit(Xs, ys, batch_size=32, epochs=30, verbose=0); sess.append(acc_seen(m, list(range(NB + i + 1))))
    A_t = [s['all'] for s in sess]
    res['ft'].append(dict(trial=t, sessions=sess, avg_acc=float(np.mean(A_t)), pd=float(A_t[0] - A_t[-1])))
    print(f"  deneme {t} Ft-CNN A_t {np.round(100*np.array(A_t),1).tolist()}", flush=True); keras.backend.clear_session()
    if not A.no_oracle:
        idx = np.concatenate([sh[i] for i in range(NN)]); Xs, ys = augment(D['Xnp'][idx], D['ynp'][idx] + NB, SEED + 500 + t)
        tf.keras.utils.set_random_seed(SEED + t); o = build(NC)
        cb = [keras.callbacks.ReduceLROnPlateau('val_accuracy', factor=0.5, patience=8, min_lr=1e-5),
              keras.callbacks.EarlyStopping('val_accuracy', patience=25, restore_best_weights=True, start_from_epoch=30)]
        h = o.fit(np.concatenate([Xb, Xs]), np.concatenate([yb, ys]), batch_size=32, validation_data=(D['Xva'].astype('float32'), D['yva']),
                  epochs=120, verbose=0, callbacks=cb)
        r = acc_seen(o, list(range(NC))); r.update(trial=t, epochs=len(h.history['loss'])); res['oracle'].append(r)
        print(f"  deneme {t} Oracle A_7 {100*r['all']:.1f}", flush=True); keras.backend.clear_session()
tmp = A.out + '.tmp'; json.dump({'protocol': 'FROZEN_PROTOCOL_V6 md5 61a0221f', 'run': os.path.basename(A.run_dir.rstrip('/')), **res}, open(tmp, 'w'), indent=1)
os.replace(tmp, A.out); print(f"  yazildi: {A.out}", flush=True)
