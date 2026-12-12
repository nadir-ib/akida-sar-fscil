"""V6 B1-ft — saticinin ImageNet AkidaNet-0.5-edge (4-bit nicemli) modelini YALNIZ taban siniflariyla ince ayarlar
(PLAN_V3_ARENA §3.2; FSCIL literaturundeki taban-oturumu ince ayari, ör. DILHyFS §3.3).
Spike uretec (1-bit, tavan 1.0) korunur, ImageNet siniflandiricisi atilir, yerine gecici Dense(n_base) kafa
takilir; egitimden sonra kafa atilip model spike_generator/relu'da kesilerek kaydedilir.
Yeni-sinif goruntuleri ve test hicbir asamada okunmaz. Model secimi kosunun azimut-ayrik VAL dilimiyle."""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from cnn2snn import load_quantized_model, set_akida_version, AkidaVersion

ap = argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--sg-ceil', type=float, default=None, help='KESIFSEL: ince ayar sirasinda spike uretec tavani (varsayilan 1.0 korunur)')
A = ap.parse_args()
H5 = os.path.expanduser('~/.keras/models/akidanet_imagenet_224_alpha_50_edge_iq8_wq4_aq4.h5')
d = np.load(A.run_dir + '/arrays.npz')
Xtr, ytr, Xva, yva = d['Xtr'], d['ytr'], d['Xva'], d['yva']
NB = int(ytr.max()) + 1
prep = lambda X: tf.repeat(tf.image.resize(tf.cast(X, tf.float32), (224, 224)), 3, -1).numpy().round().clip(0, 255)


def shift_aug(Z, r, mx=8):
    o = np.empty_like(Z)
    for i in range(len(Z)):
        dx, dy = r.integers(-mx, mx + 1, 2); o[i] = np.roll(np.roll(Z[i], dy, 0), dx, 1)
    return o


arng = np.random.default_rng(A.seed + 1)
Xa = np.concatenate([Xtr] + [shift_aug(Xtr, arng) for _ in range(2)]); ya = np.concatenate([ytr] * 3)
Xa, Xv = prep(Xa), prep(Xva)
keras.utils.set_random_seed(A.seed)
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(H5)
    if A.sg_ceil is not None:
        L = q.get_layer('spike_generator/relu')
        L.max_value_ = tf.constant(A.sg_ceil, dtype=tf.float32); L.step_ = tf.constant(A.sg_ceil / float(L.levels), dtype=tf.float32)
    for l in q.layers:                      # satici modeli 38 katmanin yalniz 6'si egitilebilir kaydedilmis
        l.trainable = True
    sg = q.get_layer('spike_generator/relu').output
    head = layers.Dense(NB, use_bias=False, name='ft_head')(layers.Flatten()(sg))
    m = keras.Model(q.input, head)
    m.compile(keras.optimizers.Adam(A.lr), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
    v0 = float(m.evaluate(Xv, yva, verbose=0)[1])
    t0 = time.perf_counter()
    h = m.fit(Xa, ya, batch_size=32, validation_data=(Xv, yva), epochs=A.epochs, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping('val_accuracy', patience=10, restore_best_weights=True)])
    t_ft = time.perf_counter() - t0
    v1 = float(m.evaluate(Xv, yva, verbose=0)[1])
    trunk = keras.Model(q.input, sg)
    os.makedirs(A.out, exist_ok=True); trunk.save(f'{A.out}/model_quant_trunk.h5')
json.dump({'backbone': 'B1-ft', 'run': os.path.basename(A.run_dir.rstrip('/')), 'n_base': NB, 'epochs_run': len(h.history['loss']),
           'lr': A.lr, 'sg_ceil': A.sg_ceil, 'trainable_weights': len(m.trainable_weights), 'val_acc_head_before': v0, 'val_acc_head_after': v1, 't_finetune_s': t_ft,
           'note': 'yalniz taban egitim + azimut-ayrik val; yeni-sinif/test okunmadi'},
          open(f'{A.out}/manifest.json', 'w'), indent=1)
print(f"[B1-ft {os.path.basename(A.run_dir)}] val {v0:.3f} -> {v1:.3f}, {len(h.history['loss'])} epoch, {t_ft:.0f}s", flush=True)
