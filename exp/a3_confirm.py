"""A3 sertlestirme (D6) — Akida kisitsiz, ImageNet on-egitimli temel cizgiler, AYNI bolmeler.
Kesifsel exp/exploratory/a3_baseline.py'den; duzeltmeler (analist A6): CPU'da (GPU'da TF segfault),
tohumlu (keras + numpy), sonuc JSONL'e arch/seed ile eklenir.
ON KAYIT: model secimi yalniz val (EarlyStopping); 45 kosunun HEPSI raporlanir; birincil A3 degeri
mimari basina 15 kosunun ortalamasi. En iyi mimarinin secilmesi karsilastirmayi bizim ALEYHIMIZE cevirir."""
import os, sys, json, time, argparse
os.environ["TF_USE_LEGACY_KERAS"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('arch')
ap.add_argument('seed', type=int); ap.add_argument('--out', required=True); A = ap.parse_args()
keras.utils.set_random_seed(A.seed)
d = np.load(A.run_dir + '/arrays.npz')
Xtr, ytr, Xva, yva, Xte, yte = d['Xtr'], d['ytr'], d['Xva'], d['yva'], d['Xte'], d['yte']
nc = int(ytr.max() + 1)
prep = lambda X: np.repeat(X.astype('float32'), 3, -1)
Xtr3, Xva3, Xte3 = prep(Xtr), prep(Xva), prep(Xte)
rng = np.random.default_rng(A.seed + 1)
def shift(X):
    o = np.empty_like(X)
    for i in range(len(X)):
        dx, dy = rng.integers(-8, 9, 2); o[i] = np.roll(np.roll(X[i], dy, 0), dx, 1)
    return o
Xa = np.concatenate([Xtr3, shift(Xtr3), shift(Xtr3)]); ya = np.concatenate([ytr] * 3)
base = dict(resnet50=keras.applications.ResNet50, densenet121=keras.applications.DenseNet121,
            effb0=keras.applications.EfficientNetB0)[A.arch]
pp = dict(resnet50=keras.applications.resnet50.preprocess_input,
          densenet121=keras.applications.densenet.preprocess_input, effb0=lambda x: x)[A.arch]
b = base(include_top=False, weights='imagenet', input_shape=(128, 128, 3), pooling='avg')
inp = keras.Input((128, 128, 3)); x = layers.Lambda(pp)(inp); x = b(x)
x = layers.Dropout(0.3)(x); out = layers.Dense(nc)(x); m = keras.Model(inp, out)
m.compile(keras.optimizers.Adam(1e-4), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
cb = [keras.callbacks.EarlyStopping('val_accuracy', patience=15, restore_best_weights=True),
      keras.callbacks.ReduceLROnPlateau('val_accuracy', factor=0.5, patience=6, min_lr=1e-6)]
t0 = time.time()
h = m.fit(Xa, ya, batch_size=32, validation_data=(Xva3, yva), epochs=80, verbose=0, callbacks=cb)
r = {'run': os.path.basename(A.run_dir), 'arch': A.arch, 'seed': A.seed, 'params': int(m.count_params()),
     'epochs': len(h.history['loss']), 'val': float(m.evaluate(Xva3, yva, verbose=0)[1]),
     'test': float(m.evaluate(Xte3, yte, verbose=0)[1]), 'train_s': time.time() - t0}
open(A.out, 'a').write(json.dumps(r) + '\n'); print("JSON " + json.dumps(r), flush=True)
