"""V7 fizibilite, kontrol 4-5: B1-ft govdesinin cipte oznitelik cikarma zamani (extract_features_v6.py ile ayni yol), SENTETIK veri.
Model: V6 SOC_f0 B1ft govdesi (yalniz agirliklar; veri okunmaz). 256 sentetik goruntu, iki gecis.
Kullanim: bench_extract.py OUT.json [N]"""
import os, sys, json, time, resource
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida

OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
MODEL = '/home/umut/DEV/Radar-Classification/runs_v6/atr/SOC_f0/B1ft/model_quant_trunk.h5'
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
res = {'N': N, 'model': MODEL, 'akida': akida.__version__, 'loadavg_start': os.getloadavg()}
dev = akida.devices()[0]
t0 = time.perf_counter()
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(MODEL)
    ak = convert(q)
ak.map(dev, hw_only=True)
res['t_load_convert_map_s'] = time.perf_counter() - t0
res['passes'] = [len(s.passes) for s in ak.sequences]; res['backends'] = [str(s.backend).split('.')[-1] for s in ak.sequences]


def prep(X):
    Y = tf.repeat(tf.image.resize(tf.cast(X, tf.float32), (224, 224), method='bilinear'), 3, axis=-1)
    return np.clip(np.round(Y.numpy()), 0, 255).astype(np.uint8)


X = np.random.default_rng(11).integers(0, 256, (N, 128, 128, 1), dtype=np.uint8)
for p in range(2):
    t0 = time.perf_counter(); tp = 0.0; Z = []
    for i in range(0, N, 128):
        a = time.perf_counter(); B = prep(X[i:i + 128]); tp += time.perf_counter() - a
        Z.append(ak.forward(B))
    t = time.perf_counter() - t0; Z = np.concatenate(Z).reshape(N, -1)
    res[f'pass{p}'] = {'t_total_s': t, 't_prep_s': tp, 'ms_per_img_total': 1000 * t / N, 'ms_per_img_chip': 1000 * (t - tp) / N,
                       'dim': int(Z.shape[1]), 'binary': bool(set(np.unique(Z).tolist()) <= {0, 1}), 'occupancy': float(Z.mean())}
res['rss_peak_GB'] = rss(); res['loadavg_end'] = os.getloadavg()
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res), flush=True)
