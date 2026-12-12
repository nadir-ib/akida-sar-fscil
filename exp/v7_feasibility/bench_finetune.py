"""V7 fizibilite, kontrol 4-5: B1-ft ince ayar zamani ve bellegi (exp/pt_finetune.py ile ayni model kurulumu), SENTETIK veri.
Gercek veri okunmaz. Iki mod:
  time N  : N goruntuluk (128x128x1 uint8 sentetik -> pt_finetune prep) 1 isinma + 2 olculen epoch, batch 32; val degerlendirme zamani
  mem  N  : pt_finetune'daki gibi 3x artirilmis tam boy dizi (N goruntu) hazirlanir, fit 3 adim; tepe RSS
Kullanim: bench_finetune.py OUT.json MODE N [NB]"""
import os, sys, json, time, resource
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from cnn2snn import load_quantized_model, set_akida_version, AkidaVersion

OUT, MODE, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); NB = int(sys.argv[4]) if len(sys.argv) > 4 else 35
H5 = os.path.expanduser('~/.keras/models/akidanet_imagenet_224_alpha_50_edge_iq8_wq4_aq4.h5')
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2   # GB (ru_maxrss kB)
prep = lambda X: tf.repeat(tf.image.resize(tf.cast(X, tf.float32), (224, 224)), 3, -1).numpy().round().clip(0, 255)
r = np.random.default_rng(7)
res = {'mode': MODE, 'N': N, 'NB': NB, 'batch': 32, 'tf': tf.__version__, 'intra_threads': tf.config.threading.get_intra_op_parallelism_threads(),
       'cpu_count': os.cpu_count(), 'loadavg_start': os.getloadavg()}
t0 = time.perf_counter()
X = r.integers(0, 256, (N, 128, 128, 1), dtype=np.uint8); y = (np.arange(N) % NB).astype(np.int32)
Xa = prep(X); del X
res['t_prep_s'] = time.perf_counter() - t0; res['Xa_GB'] = Xa.nbytes / 1024 ** 3; res['Xa_dtype'] = str(Xa.dtype)
res['rss_after_prep_GB'] = rss()
keras.utils.set_random_seed(0)
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(H5)
    for l in q.layers: l.trainable = True
    sg = q.get_layer('spike_generator/relu').output
    head = layers.Dense(NB, use_bias=False, name='ft_head')(layers.Flatten()(sg))
    m = keras.Model(q.input, head)
    m.compile(keras.optimizers.Adam(1e-4), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
    res['n_params'] = int(m.count_params()); res['sg_dim'] = int(np.prod(sg.shape[1:]))
    if MODE == 'time':
        m.fit(Xa[:64], y[:64], batch_size=32, epochs=1, verbose=0)                     # isinma / grafik derleme
        ts = []
        for _ in range(2):
            t0 = time.perf_counter(); m.fit(Xa, y, batch_size=32, epochs=1, verbose=0); ts.append(time.perf_counter() - t0)
        res['t_epoch_s'] = ts; res['ms_per_train_img'] = 1000 * min(ts) / N
        nv = min(N, 512); t0 = time.perf_counter(); m.evaluate(Xa[:nv], y[:nv], batch_size=32, verbose=0); tv = time.perf_counter() - t0
        res['ms_per_val_img'] = 1000 * tv / nv
    else:
        t0 = time.perf_counter(); m.fit(Xa, y, batch_size=32, epochs=1, steps_per_epoch=3, verbose=0); res['t_fit3steps_s'] = time.perf_counter() - t0
res['rss_peak_GB'] = rss(); res['loadavg_end'] = os.getloadavg()
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res), flush=True)
