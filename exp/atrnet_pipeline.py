"""V4 — ATRNet-STAR bagimsiz onay: veri + float + 4-bit nicemleme. FROZEN_PROTOCOL_V4_ATRNET.md.
Cikti dizini SAMPLE kosulariyla ayni bicimde (manifest.json, arrays.npz, model_float.h5,
model_quant.h5) — boylece clite_confirm.py ve ncm_baseline.py DEGISTIRILMEDEN kosar."""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

ROOT = '/home/umut/DEV/Radar-Classification/data_atrnet/extracted'
SETTINGS = {'EOC': ('EOC_depression', 'train', 'test_30'), 'SOC': ('SOC_40classes', 'train', 'test')}
N_TRAIN, N_TEST, VAL_FRAC, SEED = 200, 400, 0.20, 0

ap = argparse.ArgumentParser()
ap.add_argument('setting', choices=list(SETTINGS)); ap.add_argument('split', type=int, help='0=duman, 1..5=onay')
ap.add_argument('--out-root', default='/home/umut/DEV/Radar-Classification/runs_atrnet')
A = ap.parse_args()
sub, trd, ted = SETTINGS[A.setting]


def class_splits():
    b = ROOT
    soc = set(os.listdir(f'{b}/SOC_40classes/train')) & set(os.listdir(f'{b}/SOC_40classes/test'))
    eoc = set(os.listdir(f'{b}/EOC_depression/train')) & set(os.listdir(f'{b}/EOC_depression/test_30'))
    cls = sorted(soc & eoc)
    perm = np.random.default_rng(2026).permutation(len(cls))
    cls = [cls[i] for i in perm]
    return [cls[i * 5:(i + 1) * 5] for i in range(6)]          # 0=duman, 1..5=onay


KNOWN = class_splits()[A.split]


def files(d, c):
    return sorted(f for f in os.listdir(f'{ROOT}/{sub}/{d}/{c}') if f.endswith('.tif'))


def load(d, c, names):
    return np.stack([np.array(Image.open(f'{ROOT}/{sub}/{d}/{c}/{n}').convert('L')) for n in names])[..., None]


rng = np.random.default_rng([SEED, A.split, 0 if A.setting == 'EOC' else 1])
Xtr, ytr, Xva, yva, Xte, yte, used = [], [], [], [], [], [], {}
for i, c in enumerate(KNOWN):
    ft = files(trd, c); sel = [ft[j] for j in rng.choice(len(ft), N_TRAIN, replace=False)]
    nv = int(round(N_TRAIN * VAL_FRAC)); va, tr = sel[:nv], sel[nv:]
    fe = files(ted, c); te = [fe[j] for j in rng.choice(len(fe), min(N_TEST, len(fe)), replace=False)]
    assert not (set(tr) & set(te)) and not (set(va) & set(te)), f"dosya adi kesisimi: {c}"
    Xtr.append(load(trd, c, tr)); ytr += [i] * len(tr)
    Xva.append(load(trd, c, va)); yva += [i] * len(va)
    Xte.append(load(ted, c, te)); yte += [i] * len(te)
    used[c] = {'train': tr, 'val': va, 'test': te}
Xtr, Xva, Xte = [np.concatenate(x).astype('uint8') for x in (Xtr, Xva, Xte)]
ytr, yva, yte = [np.array(y) for y in (ytr, yva, yte)]
assert Xtr.shape[1:] == (128, 128, 1), Xtr.shape

name = f"ATR_{A.setting}_s{A.split}"
out = f"{A.out_root}/{name}"; os.makedirs(out, exist_ok=True)
print(f"[{name}] siniflar {KNOWN}  egitim {len(Xtr)} val {len(Xva)} test {len(Xte)}", flush=True)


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
fv = float(m.evaluate(Xva.astype('float32'), yva, verbose=0)[1]); ftst = float(m.evaluate(Xte.astype('float32'), yte, verbose=0)[1])
m.save(f'{out}/model_float.h5')
print(f"  float  val {fv:.3f} test {ftst:.3f}  ({len(h.history['loss'])} epoch, {t_float:.0f}s)", flush=True)

from cnn2snn import quantize, quantize_layer, set_akida_version, AkidaVersion
keras.utils.set_random_seed(SEED)
with set_akida_version(AkidaVersion.v1):
    q = quantize(m, weight_quantization=4, activ_quantization=4, input_weight_quantization=8)
    q = quantize_layer(q, 'spikegen_relu', 1)
    q.compile(keras.optimizers.Adam(5e-5), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
    q.fit(Xa.astype('float32'), ya, batch_size=32, validation_data=(Xva.astype('float32'), yva), epochs=30, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping('val_accuracy', patience=12, restore_best_weights=True)])
    qv = float(q.evaluate(Xva.astype('float32'), yva, verbose=0)[1]); qt = float(q.evaluate(Xte.astype('float32'), yte, verbose=0)[1])
    q.save(f'{out}/model_quant.h5')
print(f"  4-bit  val {qv:.3f} test {qt:.3f}", flush=True)

np.savez_compressed(f'{out}/arrays.npz', Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                    Xun=np.zeros((0, 128, 128, 1), 'uint8'))
json.dump({'run_name': name, 'config': {
    'known': KNOWN, 'unknown': [], 'npc': 10, 'num_weights': 30, 'learning_competition': 0.1, 'seed': SEED,
    'relu_max': 3.75, 'dataset': f'ATRNet-STAR {sub} {trd}->{ted}', 'setting': A.setting, 'split': A.split,
    'protocol': 'FROZEN_PROTOCOL_V4_ATRNET (md5 acc20267)'},
    'closed_set': {'float_val': fv, 'float_test': ftst, 'quant_val': qv, 'quant_test': qt},
    'files': used, 'float_epochs': len(h.history['loss'])}, open(f'{out}/manifest.json', 'w'), indent=1)
print(f"  yazildi: {out}", flush=True)
