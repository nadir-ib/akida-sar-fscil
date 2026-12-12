"""V6 H6.4 B0 kolu — V4 ile AYNI Akida-uyumlu omurga (sifirdan, tavan 3.75), V6 katman dizininin taban verisiyle egitilir.
Egitim kodu atrnet_pipeline.py (V4, FROZEN_PROTOCOL_V4_ATRNET) ile birebir ayni; yalniz veri arrays.npz'den okunur.
Cikti: <run_dir>/B0/model_float.h5, model_quant.h5, manifest.json. Yalniz Xtr/ytr/Xva/yva okunur."""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
SEED = 0
ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); A = ap.parse_args()
d = np.load(A.run_dir + '/arrays.npz'); Xtr, ytr, Xva, yva = d['Xtr'], d['ytr'], d['Xva'], d['yva']
KNOWN = list(range(int(ytr.max()) + 1)); out = A.run_dir.rstrip('/') + '/B0'; os.makedirs(out, exist_ok=True)


def shift_aug(X, r, mx=8):
    o = np.empty_like(X)
    for i in range(len(X)):
        dx, dy = r.integers(-mx, mx + 1, 2); o[i] = np.roll(np.roll(X[i], dy, 0), dx, 1)
    return o


arng = np.random.default_rng(SEED + 1)
Xa = np.concatenate([Xtr] + [shift_aug(Xtr, arng) for _ in range(2)]); ya = np.concatenate([ytr] * 3)
keras.utils.set_random_seed(SEED)
R = lambda **kw: layers.ReLU(max_value=3.75, **kw)
m = keras.Sequential([
    keras.Input((128, 128, 1)),
    layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(64, 3, padding='same', use_bias=False), layers.MaxPool2D(padding='same'), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(128, 3, padding='same', use_bias=False), layers.MaxPool2D(padding='same'), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(256, 3, padding='same', use_bias=False), layers.MaxPool2D(padding='same'), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(512, 3, padding='same', use_bias=False), layers.GlobalAvgPool2D(keepdims=True), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(512, 3, padding='same', use_bias=False, name='spikegen'), layers.BatchNormalization(), R(name='spikegen_relu'),
    layers.Flatten(), layers.Dense(len(KNOWN), use_bias=False)])
m.compile(keras.optimizers.Adam(3e-4), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
cb = [keras.callbacks.ReduceLROnPlateau('val_accuracy', factor=0.5, patience=8, min_lr=1e-5),
      keras.callbacks.EarlyStopping('val_accuracy', patience=25, restore_best_weights=True, start_from_epoch=30)]
t0 = time.perf_counter()
h = m.fit(Xa.astype('float32'), ya, batch_size=32, validation_data=(Xva.astype('float32'), yva),
          epochs=120, verbose=0, callbacks=cb)
t_float = time.perf_counter() - t0
fv = float(m.evaluate(Xva.astype('float32'), yva, verbose=0)[1]); ftst = None
m.save(f'{out}/model_float.h5')
print(f"  float  val {fv:.3f}  ({len(h.history['loss'])} epoch, {t_float:.0f}s)", flush=True)

from cnn2snn import quantize, quantize_layer, set_akida_version, AkidaVersion
keras.utils.set_random_seed(SEED)
with set_akida_version(AkidaVersion.v1):
    q = quantize(m, weight_quantization=4, activ_quantization=4, input_weight_quantization=8)
    q = quantize_layer(q, 'spikegen_relu', 1)
    q.compile(keras.optimizers.Adam(5e-5), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
    q.fit(Xa.astype('float32'), ya, batch_size=32, validation_data=(Xva.astype('float32'), yva), epochs=30, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping('val_accuracy', patience=12, restore_best_weights=True)])
    qv = float(q.evaluate(Xva.astype('float32'), yva, verbose=0)[1]); qt = None
    q.save(f'{out}/model_quant.h5')
print(f"  4-bit  val {qv:.3f}", flush=True)

json.dump({'backbone': 'B0', 'relu_max': 3.75, 'float_val': fv, 'quant_val': qv, 'float_epochs': len(h.history['loss']),
           'note': 'V4 egitim kodu; test okunmadi'}, open(f'{out}/manifest.json', 'w'), indent=1)
print(f"  yazildi: {out}", flush=True)
