"""Asama 1: veri + float egitim. TF yalnizca — akida calisma zamani import EDILMEZ.

B1 (denetim): model secimi artik TEST uzerinde degil, azimut-ayrik VAL dilimi uzerinde.
Test kumesi bu asamada yalnizca kaydedilir, hicbir karar ona bakarak alinmaz.
"""
import os, sys, json, argparse, collections
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
os.environ.setdefault("OMP_NUM_THREADS","8"); os.environ.setdefault("TF_NUM_INTRAOP_THREADS","8")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tracker import Tracker
from data_sample import build_split, leak_check, to_arrays

ap = argparse.ArgumentParser()
ap.add_argument('--split-id', type=int, required=True, help='exp/splits.json icindeki bolme')
ap.add_argument('--k-measured', type=float, default=1.0)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--epochs-float', type=int, default=120)
ap.add_argument('--epochs-quant', type=int, default=30)
ap.add_argument('--npc', type=int, default=10)      # FROZEN_PROTOCOL K2
ap.add_argument('--num-weights', type=int, default=30)  # FROZEN_PROTOCOL K2
ap.add_argument('--learning-competition', type=float, default=0.1)
ap.add_argument('--aug-copies', type=int, default=2)
ap.add_argument('--aug-shift-px', type=int, default=8)
ap.add_argument('--relu-max', type=float, default=3.75)
ap.add_argument('--n-repeats', type=int, default=5)   # FROZEN_PROTOCOL K4
ap.add_argument('--name', default='osr')
A = ap.parse_args()
np.random.seed(A.seed); keras.utils.set_random_seed(A.seed)

# W1: bolmeler splits.json'dan OKUNUR, elle yazilmaz
SP = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splits.json')))
sp = SP['splits'][A.split_id]
KNOWN, UNKNOWN = sp['known'], sp['unknown']
assert not (set(KNOWN) & set(UNKNOWN)), "bilinen/bilinmeyen kesisiyor"
assert set(KNOWN) | set(UNKNOWN) == set(SP['classes']), "sinif kaybi"

SG = 'spikegen_relu'
cfg = vars(A) | {'known': KNOWN, 'unknown': UNKNOWN,
                 'near_unknown': sp['near_unknown'], 'far_unknown': sp['far_unknown'],
                 'taxonomy_source': SP['taxonomy_source'],
                 'spikegen_layer': SG, 'weight_bits': 4, 'activ_bits': 4,
                 'input_weight_bits': 8, 'spikegen_bits': 1,
                 'protocol': 'SAMPLE canonical 17deg + azimuth-disjoint val'}
tk = Tracker(f"{A.name}_s{A.split_id}", cfg)

tr, va, te, un = build_split(KNOWN, UNKNOWN, k_measured=A.k_measured, seed=A.seed)
lc = leak_check(tr, va, te, un, KNOWN, UNKNOWN)
tk.log_data(known=KNOWN, unknown=UNKNOWN,
            split_rule=f"test=olculmus@17deg; val=azimut-ayrik@{lc['val_elevations']}; "
                       f"egitim@{lc['train_elevations']}; k={A.k_measured}",
            train_files=[r['path'] for r in tr], test_files=[r['path'] for r in te],
            unknown_files=[r['path'] for r in un],
            class_counts={'train': dict(collections.Counter(r['cls'] for r in tr)),
                          'val': dict(collections.Counter(r['cls'] for r in va)),
                          'test': dict(collections.Counter(r['cls'] for r in te)),
                          'unknown': dict(collections.Counter(r['cls'] for r in un))},
            leak_check=lc)
assert lc['n_leaked'] == 0, "SIZINTI — durduruldu"
assert lc['val_azimuth_disjoint'], "val azimutlari egitimle ortusuyor — durduruldu"
assert lc['class_disjoint'], "sinif kesisimi — durduruldu"
# WARN-2 (denetim): metin dort butunluk denetiminin de "asserted" oldugunu soyluyordu,
# ama elevasyon kurali yalnizca hesaplanip manifeste yaziliyordu.
assert lc['elevation_disjoint'], "test elevasyonu egitim/val icinde — durduruldu"

Xtr, ytr = to_arrays(tr, KNOWN); Xva, yva = to_arrays(va, KNOWN)
Xte, yte = to_arrays(te, KNOWN); Xun, _ = to_arrays(un, UNKNOWN)
tk.note(f"egitim {len(Xtr)} / val {len(Xva)} / test {len(Xte)} / bilinmeyen {len(Xun)}")

def shift_aug(X, rng, mx):
    o = np.empty_like(X)
    for i in range(len(X)):
        dx, dy = rng.integers(-mx, mx+1, 2); o[i] = np.roll(np.roll(X[i], dy, 0), dx, 1)
    return o
arng = np.random.default_rng(A.seed + 1)
Xa = np.concatenate([Xtr] + [shift_aug(Xtr, arng, A.aug_shift_px) for _ in range(A.aug_copies)])
ya = np.concatenate([ytr] * (A.aug_copies + 1))
Xaf, Xvaf, Xtef = Xa.astype('float32'), Xva.astype('float32'), Xte.astype('float32')
tk.note(f"augmentasyon sonrasi egitim {len(Xa)}")

def build(n):
    # relu_max <= 0 -> sinirsiz rektifier (A5'i val dilimi uzerinde olcmek icin).
    # Pozitif degerlerde davranis DEGISMEZ, onaylayici kosular etkilenmez.
    _mv = A.relu_max if A.relu_max > 0 else None
    R = lambda **kw: layers.ReLU(max_value=_mv, **kw)
    return keras.Sequential([
        keras.Input((128,128,1)),
        layers.Conv2D(32,3,strides=2,padding='same',use_bias=False), layers.BatchNormalization(), R(),
        layers.SeparableConv2D(64,3,padding='same',use_bias=False), layers.MaxPool2D(padding='same'),
            layers.BatchNormalization(), R(),
        layers.SeparableConv2D(128,3,padding='same',use_bias=False), layers.MaxPool2D(padding='same'),
            layers.BatchNormalization(), R(),
        layers.SeparableConv2D(256,3,padding='same',use_bias=False), layers.MaxPool2D(padding='same'),
            layers.BatchNormalization(), R(),
        layers.SeparableConv2D(512,3,padding='same',use_bias=False), layers.GlobalAvgPool2D(keepdims=True),
            layers.BatchNormalization(), R(),
        layers.SeparableConv2D(512,3,padding='same',use_bias=False,name='spikegen'),
            layers.BatchNormalization(), R(name=SG),
        layers.Flatten(), layers.Dense(n,use_bias=False)])

m = build(len(KNOWN))
m.compile(keras.optimizers.Adam(3e-4), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
cb = [keras.callbacks.ReduceLROnPlateau('val_accuracy', factor=0.5, patience=8, min_lr=1e-5),
      keras.callbacks.EarlyStopping('val_accuracy', patience=25, restore_best_weights=True)]
print("\n>>> float egitim (model secimi VAL uzerinde)", flush=True)
h = m.fit(Xaf, ya, batch_size=32, validation_data=(Xvaf, yva),
          epochs=A.epochs_float, verbose=2, callbacks=cb)
tk.log_history('float', h)
tk.m['closed_set']['float_val']  = {'accuracy': float(m.evaluate(Xvaf, yva, verbose=0)[1])}
tk.m['closed_set']['float_test'] = {'accuracy': float(m.evaluate(Xtef, yte, verbose=0)[1])}
m.save(f'{tk.dir}/model_float.h5')
print(f"float  val={tk.m['closed_set']['float_val']['accuracy']*100:.1f}%  "
      f"test={tk.m['closed_set']['float_test']['accuracy']*100:.1f}%", flush=True)

np.savez_compressed(f'{tk.dir}/arrays.npz', Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva,
                    Xte=Xte, yte=yte, Xun=Xun)
np.savez_compressed(f'{tk.dir}/aug.npz', Xa=Xa, ya=ya)
tk.save(stage='stage1')
print(f"ASAMA1_DIZIN={tk.dir}", flush=True)
