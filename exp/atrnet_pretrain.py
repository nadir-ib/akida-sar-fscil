"""V6 B2 — Akida-uyumlu omurganin ATRNet-STAR ile alan-ici on egitimi (PLAN_V3_ARENA §3.2, F1.2/F4.2).
SIZINTI KURALI (dogrulayici B-1, 1 Ekim duzeltmesi): kaynak AILEYE baglidir ve yalniz o ailenin testinden ayriktir.
  EOC ailesi: EOC_depression/train (15 derece); yasak = EOC test_30/45/60.
     (SOC_40/train YASAK: 17 379 dosyasi EOC test_30 ile ayni.)
  SOC ailesi: SOC_40classes/train; yasak = SOC_40/test.
     (EOC_depression/train SOC_40/test ile kesisir -> SOC ailesinde kullanilamaz; assert ilk kosuda yakaladi.)
Bir ailenin B2'si diger ailenin onayinda KULLANILMAZ. Mimari, nicemleme ve egitim ayarlari atrnet_pipeline.py (V4) ile ayni; yalniz
sinif sayisi ve goruntu sayisi farkli. Cikti: <out>/model_float.h5, model_quant.h5, manifest.json."""
import os, sys, json, time, argparse, hashlib
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

ROOT = '/home/umut/DEV/Radar-Classification/data_atrnet/extracted'
FAM = {'EOC': (('EOC_depression', 'train'), [('EOC_depression', 'test_30'), ('EOC_depression', 'test_45'), ('EOC_depression', 'test_60')]),
       'SOC': (('SOC_40classes', 'train'), [('SOC_40classes', 'test')])}
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True); ap.add_argument('--family', required=True, choices=list(FAM))
ap.add_argument('--exclude', default='', help='virgulle ayrilmis, on egitimden cikarilacak siniflar (katmanin yeni grubu)')
ap.add_argument('--n-per-class', type=int, default=360); ap.add_argument('--val-frac', type=float, default=1 / 6)
ap.add_argument('--relu-max', type=float, default=3.75); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--epochs', type=int, default=120)
ap.add_argument('--resume-quant', action='store_true', help='model_float.h5 varsa float egitimi atla (arac zinciri cokmesi sonrasi)')
A = ap.parse_args()
SRC, TESTS = FAM[A.family]

listdir = lambda *p: sorted(os.listdir(os.path.join(ROOT, *p)))
classes = [c for c in listdir(*SRC) if c not in set(filter(None, A.exclude.split(',')))]
forbidden = set()
for sub, d in TESTS:
    for c in listdir(sub, d):
        forbidden |= set(listdir(sub, d, c))
rng = np.random.default_rng([A.seed, 6060])
X, y, Xv, yv, used = [], [], [], [], {}
for i, c in enumerate(classes):
    f = [x for x in listdir(*SRC, c) if x.endswith('.tif')]
    sel = [f[j] for j in rng.choice(len(f), min(A.n_per_class, len(f)), replace=False)]
    assert not (set(sel) & forbidden), f"SIZINTI: {c} on-egitim dosyasi onay testinde"
    nv = int(round(len(sel) * A.val_frac)); va, tr = sel[:nv], sel[nv:]
    load = lambda names: np.stack([np.array(Image.open(os.path.join(ROOT, *SRC, c, n)).convert('L')) for n in names])[..., None]
    X.append(load(tr)); y += [i] * len(tr); Xv.append(load(va)); yv += [i] * len(va); used[c] = sel
X, Xv = np.concatenate(X).astype('uint8'), np.concatenate(Xv).astype('uint8'); y, yv = np.array(y), np.array(yv)
os.makedirs(A.out, exist_ok=True)
print(f"[B2 {os.path.basename(A.out)}] {len(classes)} sinif, egitim {len(X)} val {len(Xv)}, cikarilan {A.exclude or '-'}", flush=True)


def shift_aug(Z, r, mx=8):
    o = np.empty_like(Z)
    for i in range(len(Z)):
        dx, dy = r.integers(-mx, mx + 1, 2); o[i] = np.roll(np.roll(Z[i], dy, 0), dx, 1)
    return o


arng = np.random.default_rng(A.seed + 1)
Xa = np.concatenate([X] + [shift_aug(X, arng) for _ in range(2)]); ya = np.concatenate([y] * 3)
keras.utils.set_random_seed(A.seed)
R = lambda **kw: layers.ReLU(max_value=A.relu_max, **kw)
m = keras.Sequential([
    keras.Input((128, 128, 1)),
    layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(64, 3, padding='same', use_bias=False), layers.MaxPool2D(padding='same'), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(128, 3, padding='same', use_bias=False), layers.MaxPool2D(padding='same'), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(256, 3, padding='same', use_bias=False), layers.MaxPool2D(padding='same'), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(512, 3, padding='same', use_bias=False), layers.GlobalAvgPool2D(keepdims=True), layers.BatchNormalization(), R(),
    layers.SeparableConv2D(512, 3, padding='same', use_bias=False, name='spikegen'), layers.BatchNormalization(), R(name='spikegen_relu'),
    layers.Flatten(), layers.Dense(len(classes), use_bias=False)])
m.compile(keras.optimizers.Adam(3e-4), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
cb = [keras.callbacks.ReduceLROnPlateau('val_accuracy', factor=0.5, patience=8, min_lr=1e-5),
      keras.callbacks.EarlyStopping('val_accuracy', patience=25, restore_best_weights=True, start_from_epoch=30)]
if A.resume_quant and os.path.exists(f'{A.out}/model_float.h5'):
    m = keras.models.load_model(f'{A.out}/model_float.h5', compile=False)
    m.compile(keras.optimizers.Adam(3e-4), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
    n_ep, t_float = None, None
    print("  float model diskten yuklendi (--resume-quant)", flush=True)
else:
    t0 = time.perf_counter()
    h = m.fit(Xa.astype('float32'), ya, batch_size=32, validation_data=(Xv.astype('float32'), yv), epochs=A.epochs, verbose=0, callbacks=cb)
    t_float = time.perf_counter() - t0; n_ep = len(h.history['loss'])
    m.save(f'{A.out}/model_float.h5')
fv = float(m.evaluate(Xv.astype('float32'), yv, verbose=0)[1])
print(f"  float val {fv:.3f} ({n_ep} epoch, {t_float}s)", flush=True)

from cnn2snn import quantize, quantize_layer, set_akida_version, AkidaVersion
keras.utils.set_random_seed(A.seed)
with set_akida_version(AkidaVersion.v1):
    q = quantize(m, weight_quantization=4, activ_quantization=4, input_weight_quantization=8)
    q = quantize_layer(q, 'spikegen_relu', 1)
    q.compile(keras.optimizers.Adam(5e-5), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
    q.fit(Xa.astype('float32'), ya, batch_size=32, validation_data=(Xv.astype('float32'), yv), epochs=30, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping('val_accuracy', patience=12, restore_best_weights=True)])
    qv = float(q.evaluate(Xv.astype('float32'), yv, verbose=0)[1]); q.save(f'{A.out}/model_quant.h5')
print(f"  4-bit val {qv:.3f}", flush=True)
json.dump({'backbone': 'B2', 'family': A.family, 'source': '/'.join(SRC), 'classes': classes, 'excluded': A.exclude, 'n_per_class': A.n_per_class,
           'relu_max': A.relu_max, 'seed': A.seed, 'float_val': fv, 'quant_val': qv, 'float_epochs': n_ep,
           't_float_s': t_float, 'leak_check': {'forbidden_files': len(forbidden), 'intersection': 0},
           'files_sha': hashlib.sha256(json.dumps(used, sort_keys=True).encode()).hexdigest()[:16], 'files': used},
          open(f'{A.out}/manifest.json', 'w'), indent=1)
print(f"  yazildi: {A.out}", flush=True)
