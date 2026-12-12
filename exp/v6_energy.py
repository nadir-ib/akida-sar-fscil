"""F6.2 — V6 enerji/sure sinirlari (BETIMSEL; ön kayitli hipotez yok). Kart gucu okunamaz (M.2): kart enerjisi
yalniz UST SINIR = P_max x sure. Host enerjisi RAPL paket-0, bosta guc cikarilarak (ayni sureli bosta pencere).
Fazlar donusumlu (A,B,C,D,I) x N tekrar; esleme/derleme olcum penceresi DISINDA.
  A: cipte ogrenme, F kolu (taban fit + 5x(1+4) atis/sinif artimli fit), oznitelikler hazir
  B: host NCM ayni ogrenme (sinif ortalamalari)
  C: cipte omurga cikarimi (B1-ft, 2 gecis) — 256 test goruntusu
  D: AYNI nicemli omurganin CPU'da (keras) cikarimi — ayni 256 goruntu
  I: bosta pencere
Girdi: bir V6 katman dizini (EOC_f0)."""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tensorflow as tf
import akida
from akida import InputData, FullyConnected, AkidaUnsupervised
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import novel_data as nd

ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--reps', type=int, default=10)
ap.add_argument('--out', required=True); A = ap.parse_args()
RAPL = '/sys/class/powercap/intel-rapl:0/energy_uj'; MAXR = int(open('/sys/class/powercap/intel-rapl:0/max_energy_range_uj').read())
uj = lambda: int(open(RAPL).read())
P_BOUND = {'datasheet_pkg_W': 2.53, 'slot_W': 25.0}


def measure(fn):
    e0, t0 = uj(), time.perf_counter(); fn(); t1, e1 = time.perf_counter(), uj()
    return t1 - t0, ((e1 - e0) % MAXR) / 1e6


E = A.run_dir + '/v6'; Z = np.load(E + '/f_b1_clite.npz'); meta = json.load(open(E + '/f_b1_clite.json'))
Ftr, ytr, Fnp, ynp0 = Z['Ftr'], Z['ytr'], Z['Fnp'], Z['ynp']; NB, NN = meta['n_base'], meta['n_novel']; NC = NB + NN; DIM = Ftr.shape[1]
W = int(np.floor(1.2 * np.median(Ftr.sum(1)))); sh = nd.shots(ynp0, meta['seed'], 0, 5)
idx = np.concatenate([sh[c] for c in range(NN)])
Xs = np.concatenate([Fnp[idx], Z['Fnp_aug'][idx].reshape(-1, DIM)]); ys = np.concatenate([ynp0[idx], np.repeat(ynp0[idx], 4)]) + NB
dev = akida.devices()[0]


def fresh():
    m = akida.Model(); m.add(InputData(input_shape=(1, 1, DIM), input_bits=1)); m.add(FullyConnected(units=NC * 10, activation=False))
    m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=0.1)); m.map(dev, hw_only=True); return m


D = nd.load(A.run_dir); X256 = D['Xte'][:256]
prep = lambda X: tf.repeat(tf.image.resize(tf.cast(X, tf.float32), (224, 224)), 3, -1).numpy().round().clip(0, 255).astype(np.uint8)
X224 = prep(X256)
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(A.run_dir + '/B1ft/model_quant_trunk.h5')
    L = q.get_layer('spike_generator/relu'); c = meta['ceil']
    L.max_value_ = tf.constant(c, dtype=tf.float32); L.step_ = tf.constant(c / float(L.levels), dtype=tf.float32)
    ak = convert(q)
ak.map(dev, hw_only=True); ak.forward(X224[:8]); q.predict(X224[:8].astype(np.float32), verbose=0)   # isinma

R = {k: [] for k in 'ABCDI'}
for r in range(A.reps):
    m = fresh()
    R['A'].append(measure(lambda: (m.fit(Ftr.reshape(-1, 1, 1, DIM), ytr.astype(np.int32)), m.fit(Xs.reshape(-1, 1, 1, DIM), ys.astype(np.int32)))))
    ak.map(dev, hw_only=True)
    R['B'].append(measure(lambda: (np.stack([Ftr[ytr == k].mean(0) for k in range(NB)]), np.stack([Xs[ys == NB + k].mean(0) for k in range(NN)]))))
    R['C'].append(measure(lambda: ak.forward(X224)))
    R['D'].append(measure(lambda: q.predict(X224.astype(np.float32), batch_size=64, verbose=0)))
    tI = max(R['A'][-1][0], R['C'][-1][0], 0.5); R['I'].append(measure(lambda: time.sleep(tI)))
P_idle = np.mean([e / t for t, e in R['I']])
summ = {}
for k, name in (('A', 'chip_learning_F'), ('B', 'host_ncm_learning'), ('C', 'chip_backbone_inference_256'), ('D', 'cpu_backbone_inference_256')):
    t = np.array([x[0] for x in R[k]]); e = np.array([x[1] for x in R[k]]); ex = e - P_idle * t
    summ[name] = dict(t_s=float(t.mean()), t_s_std=float(t.std(ddof=1)), host_pkg_J=float(e.mean()), host_pkg_excess_J=float(ex.mean()),
                      host_pkg_excess_J_std=float(ex.std(ddof=1)))
    if k in 'AC':
        summ[name]['card_bound_J'] = {b: float(P * t.mean()) for b, P in P_BOUND.items()}
summ['P_idle_W'] = float(P_idle)
out = dict(note='BETIMSEL; kart gucu olculmedi (M.2), yalniz ust sinir', run=os.path.basename(A.run_dir), W=W, reps=A.reps, summary=summ,
           raw={k: v for k, v in R.items()})
json.dump(out, open(A.out, 'w'), indent=1)
for k, v in summ.items(): print(k, v)
