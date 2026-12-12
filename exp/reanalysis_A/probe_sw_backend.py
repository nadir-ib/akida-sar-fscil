"""Reanalysis A probe: does the Akida SOFTWARE backend (no device, no map) reproduce saved V6 chip-extracted
features bit for bit on a small slice? Also times the forward pass. No akida device call is made."""
import os, sys, time, json
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
run = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
meta = json.load(open(f'{run}/v6/f_b1_clite.json')); CEIL = meta['ceil']
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(f'{run}/B1ft/model_quant_trunk.h5')
    L = [l for l in q.layers if l.name == 'spike_generator/relu'][0]
    L.max_value_ = tf.constant(CEIL, dtype=tf.float32); L.step_ = tf.constant(CEIL / float(L.levels), dtype=tf.float32)
    ak = convert(q)
def prep(X):
    Y = tf.image.resize(tf.cast(X, tf.float32), (224, 224), method='bilinear'); Y = tf.repeat(Y, 3, axis=-1)
    return np.clip(np.round(Y.numpy()), 0, 255).astype(np.uint8)
d = np.load(f'{run}/arrays.npz'); X = d['Xtr'][:n]
Fs = np.load(f'{run}/v6/f_b1_clite.npz')['Ftr'][:n]
t = time.time(); Z = ak.forward(prep(X)).reshape(n, -1); dt = time.time() - t
print('sec/img', dt / n, 'equal', np.array_equal(Z.astype(np.uint8), Fs), 'ndiff', int((Z.astype(np.uint8) != Fs).sum()), 'uniq', np.unique(Z))
