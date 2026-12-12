"""Host CPU enerji olcumu — RAPL. Cip gucu DEGIL, HOST gucu.

NEDEN: NCM sonucu (P3/P3b) cip ustu ogrenmenin dogruluk ve hiz avantaji olmadigini
gosterdi. Geriye kalan tek argüman "host gerekmiyor". Bu betik o argumani DOGRUDAN test eder:

  Yol A (cip ustu ogrenme): ak.fit() — host 2087 ms boyunca PCIe uzerinden goruntu besler
  Yol B (host NCM)        : ak.forward() + 0.14 ms numpy

Ikisi de ayni ileri gecisi icerir; FARK, cip ustu agirlik guncellemeleri vs host NCM.
Eger cipi beslemek NCM'den pahaliysa, cip ustu ogrenme host enerjisi bile kazandirmiyor.

OLCULEN: Intel RAPL package-0 (core + uncore). Sistem geneli DEGIL, PCIe karti DEGIL.
IZIN: /sys/class/powercap/intel-rapl:0/energy_uj dosyasi 400 root (PLATYPUS onlemi).
      Acmak icin:  sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj
      veya:        sudo sysctl kernel.perf_event_paranoid=0   (perf yolu icin)
"""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf

RAPL = '/sys/class/powercap/intel-rapl:0/energy_uj'
RAPL_MAX = '/sys/class/powercap/intel-rapl:0/max_energy_range_uj'


def rapl_ok():
    try:
        open(RAPL).read(); return True
    except Exception:
        return False


def read_uj():
    return int(open(RAPL).read().strip())


class Meter:
    """RAPL sayaci; sarma (wrap) duzeltmesi yapar."""
    def __init__(self):
        self.max = int(open(RAPL_MAX).read().strip())
    def __enter__(self):
        self.t0 = time.perf_counter(); self.e0 = read_uj(); return self
    def __exit__(self, *a):
        self.e1 = read_uj(); self.t1 = time.perf_counter()
        d = self.e1 - self.e0
        if d < 0: d += self.max
        self.uj = d; self.s = self.t1 - self.t0
        self.j = d / 1e6; self.w = self.j / self.s if self.s > 0 else float('nan')


if not rapl_ok():
    print("RAPL OKUNAMIYOR. Once su komutu calistirin:\n"
          "  sudo chmod a+r /sys/class/powercap/intel-rapl:*/energy_uj\n"
          f"  (dosya: {RAPL}, izin: {oct(os.stat(RAPL).st_mode)[-3:] if os.path.exists(RAPL) else 'yok'})")
    sys.exit(2)

ap = argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--clite', required=True)
ap.add_argument('--repeats', type=int, default=5); ap.add_argument('--out', required=True)
A = ap.parse_args()

from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida
from akida import FullyConnected, AkidaUnsupervised

C = json.load(open(A.run_dir + '/manifest.json'))['config']
KN, NPC, W, SEED, LC = C['known'], C['npc'], C['num_weights'], C['seed'], C['learning_competition']
NC = len(KN); CEIL = json.load(open(A.clite))['chosen_ceil']
d = np.load(A.run_dir + '/arrays.npz'); Xtr, ytr = d['Xtr'], d['ytr']
dev = akida.devices()[0]
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(A.run_dir + '/model_quant.h5')
    L = [l for l in q.layers if l.name == 'spikegen_relu'][0]
    L.max_value_ = tf.constant(CEIL, dtype=tf.float32)
    L.step_ = tf.constant(CEIL / float(L.levels), dtype=tf.float32)
    ak = convert(q)
ak.map(dev, hw_only=True); ak.pop_layer(); ak.map(dev, hw_only=True)

res = {'run': os.path.basename(A.run_dir), 'ceil': CEIL, 'n_train': int(len(Xtr)),
       'scope': 'Intel RAPL package-0 (core+uncore). SISTEM GENELI DEGIL, PCIe KARTI DEGIL.',
       'phases': {}}


def _rec(name, es, ws, ss):
    res['phases'][name] = {'joules_mean': float(np.mean(es)), 'joules_std': float(np.std(es, ddof=1)) if len(es) > 1 else 0.0,
                           'watts_mean': float(np.mean(ws)), 'seconds_mean': float(np.mean(ss)), 'n': len(es)}
    p = res['phases'][name]
    print(f"  {name:28s} {p['joules_mean']:8.3f} J   {p['watts_mean']:6.2f} W   {p['seconds_mean']*1000:8.1f} ms", flush=True)


def edge_on():
    """Derleme + esleme — OLCUM PENCERESI DISINDA cagrilir (denetim MOD1)."""
    if len(ak.layers) and ak.layers[-1].name == 'edge': ak.pop_layer()
    ak.add(FullyConnected(name='edge', units=NC * NPC, activation=False))
    ak.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC))
    ak.map(dev, hw_only=True)


def edge_off():
    """Yol B 512-boyutlu OMURGA ozniteligi uzerinde calismali, edge potansiyeli uzerinde degil (MOD1)."""
    if len(ak.layers) and ak.layers[-1].name == 'edge':
        ak.pop_layer(); ak.map(dev, hw_only=True)


print(f"[{res['run']}] RAPL package-0, tavan {CEIL}, n_train={len(Xtr)}", flush=True)
_rng = np.random.default_rng(SEED + 7)
_per = {c: np.where(ytr == c)[0] for c in range(NC)}
SHOT = np.concatenate([_rng.choice(v, size=5, replace=False) for v in _per.values()])
pm = np.random.default_rng(SEED + 7).permutation(len(Xtr))
REG = {k: ([], [], []) for k in ('bos_bekleme_2s', 'YOL_A_cip_ustu_ogrenme', 'YOL_B_tam_ileri+NCM',
                                 'YOL_A_5atis_cip_ustu', 'YOL_B_5atis_ileri+NCM')}


def meas(name, fn):
    with Meter() as m:
        fn()
    e, w, t = REG[name]; e.append(m.j); w.append(m.w); t.append(m.s)


def B_path(X, y):
    G = ak.forward(X).reshape(len(X), -1).astype(np.float32)
    assert G.shape[1] > NC * NPC, f"yanlis katman: oznitelik boyutu {G.shape[1]}"
    mus = np.stack([G[y == c].mean(0) for c in range(NC)])
    mus /= np.maximum(np.linalg.norm(mus, axis=1, keepdims=True), 1e-9)


# fazlar IC ICE: her turda bosta -> A -> B -> A5 -> B5 (sira kaymasi ve isil suruklenme dengelenir)
for r in range(A.repeats):
    meas('bos_bekleme_2s', lambda: time.sleep(2.0))
    edge_on(); meas('YOL_A_cip_ustu_ogrenme', lambda: ak.fit(Xtr[pm], ytr[pm].astype(np.int32)))
    edge_off(); meas('YOL_B_tam_ileri+NCM', lambda: B_path(Xtr, ytr))
    edge_on(); meas('YOL_A_5atis_cip_ustu', lambda: ak.fit(Xtr[SHOT], ytr[SHOT].astype(np.int32)))
    edge_off(); meas('YOL_B_5atis_ileri+NCM', lambda: B_path(Xtr[SHOT], ytr[SHOT]))
for k, (e, w, t) in REG.items():
    _rec(k, e, w, t)

idle_w = res['phases']['bos_bekleme_2s']['watts_mean']
for k in ('YOL_A_cip_ustu_ogrenme', 'YOL_B_tam_ileri+NCM',
          'YOL_A_5atis_cip_ustu', 'YOL_B_5atis_ileri+NCM'):
    p = res['phases'][k]
    p['joules_over_idle'] = p['joules_mean'] - idle_w * p['seconds_mean']
a = res['phases']['YOL_A_cip_ustu_ogrenme']; b = res['phases']['YOL_B_tam_ileri+NCM']
a5 = res['phases']['YOL_A_5atis_cip_ustu']; b5 = res['phases']['YOL_B_5atis_ileri+NCM']
res['verdict'] = {
    'tam_A_minus_B_J': a['joules_mean'] - b['joules_mean'],
    'tam_A_minus_B_J_over_idle': a['joules_over_idle'] - b['joules_over_idle'],
    '5atis_A_minus_B_J': a5['joules_mean'] - b5['joules_mean'],
    '5atis_A_minus_B_J_over_idle': a5['joules_over_idle'] - b5['joules_over_idle'],
    'idle_W': idle_w,
    'note': 'Pozitif ise cip ustu ogrenme HOST enerjisini de ARTIRIYOR demektir. '
            'Cipin KENDI enerjisi bu olcumde YOK. Fark SURE kaynakli; ortalama guc ayri raporlanir.',
    'protocol_fix': '29 Eylul denetimi MOD1: derleme/esleme pencere disi, B 512-boyutlu oznitelikte, fazlar ic ice.'}
json.dump(res, open(A.out, 'w'), indent=1)
print(f"\n  tam veri : YOL_A - YOL_B = {res['verdict']['tam_A_minus_B_J']:+.3f} J "
      f"(bosta cikarilmis {res['verdict']['tam_A_minus_B_J_over_idle']:+.3f} J)")
print(f"  5 atis   : YOL_A - YOL_B = {res['verdict']['5atis_A_minus_B_J']:+.3f} J "
      f"(bosta cikarilmis {res['verdict']['5atis_A_minus_B_J_over_idle']:+.3f} J)")
print(f"  yazildi: {A.out}", flush=True)
