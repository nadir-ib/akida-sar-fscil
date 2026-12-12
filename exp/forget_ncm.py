"""P2b-1 — host NCM'in artimli davranisi. Cip ustu ogrenmenin DOGRUDAN rakibi.

P2 (cip) ile BIREBIR ayni tasarim: ayni bolmeler, ayni C(5,3)=10 kombinasyon,
taban = 3 sinif tam veri, artimli = 2 sinif 5-atis, 10 tekrar, iki senaryo (seq/step).
Tek fark: ogrenme cipte degil, host'ta sinif ortalamasi olarak.

NEDEN GEREKLI: P2 sonucu Acc(base) -1.70 puan verdi ama bu sayi BAGLAMSIZ —
literatur PD raporluyor ve PD unutma olcmuyor (sifir-unutmali Oracle bile PD 31.84).
NCM, cipin dogrudan rakibi oldugu icin asil karsilastirma bu.

BEKLENTI (on kayit): NCM'de de taban sinif ortalamalari DEGISMEZ (yapisal), yani I3a
NCM icin de gecerli olmali. Asil soru I3b: karar uzayi girisimi kimde daha buyuk?
"""
import os, sys, json, time, argparse, itertools
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida

SHOTS = 5; N_TIE = 20
ap = argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--clite', required=True)
ap.add_argument('--repeats', type=int, default=10); ap.add_argument('--out', required=True)
A = ap.parse_args()

C = json.load(open(A.run_dir + '/manifest.json'))['config']
KN, SEED = C['known'], C['seed']; NC = len(KN)
CEIL = json.load(open(A.clite))['chosen_ceil']
d = np.load(A.run_dir + '/arrays.npz')
Xtr, ytr, Xte, yte = d['Xtr'], d['ytr'], d['Xte'], d['yte']
dev = akida.devices()[0]

# oznitelikler BIR KEZ cikarilir — cip ustu ogrenicinin gordugunun aynisi
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(A.run_dir + '/model_quant.h5')
    L = [l for l in q.layers if l.name == 'spikegen_relu'][0]
    L.max_value_ = tf.constant(CEIL, dtype=tf.float32)
    L.step_ = tf.constant(CEIL / float(L.levels), dtype=tf.float32)
    ak = convert(q)
ak.map(dev, hw_only=True); ak.pop_layer(); ak.map(dev, hw_only=True)
Ftr = ak.forward(Xtr).reshape(len(Xtr), -1).astype(np.float32)
Fte = ak.forward(Xte).reshape(len(Xte), -1).astype(np.float32)
del ak
print(f"[{os.path.basename(A.run_dir)}] tavan={CEIL}, oznitelik {Ftr.shape}", flush=True)

Zte = Fte / np.maximum(np.linalg.norm(Fte, axis=1, keepdims=True), 1e-9)


def proto(idx, y):
    m = np.stack([Ftr[idx][y[idx] == c].mean(0) if (y[idx] == c).any() else np.zeros(Ftr.shape[1])
                  for c in range(NC)])
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def score(S, classes, restrict, rng):
    msk = np.isin(yte, classes); P = S[msk]
    sel = np.arange(NC) if restrict is None else np.asarray(restrict)
    P = P[:, sel]
    ismax = (P == P.max(1, keepdims=True))
    draws = [float((sel[(rng.random(P.shape) * ismax).argmax(1)] == yte[msk]).mean())
             for _ in range(N_TIE)]
    return {'argmax': float((sel[P.argmax(1)] == yte[msk]).mean()),
            'tie_random': float(np.mean(draws)), 'n': int(msk.sum())}


results = []
for BASE in itertools.combinations(range(NC), 3):
    BASE = list(BASE); NEW = [c for c in range(NC) if c not in BASE]
    for rep in range(A.repeats):
        rng = np.random.default_rng(SEED + 7 + rep)
        ib = np.where(np.isin(ytr, BASE))[0]
        t0 = time.perf_counter(); M1 = proto(ib, ytr); t_base = time.perf_counter() - t0
        Sb = Zte @ M1.T
        before_r = score(Sb, BASE, BASE, rng); before_f = score(Sb, BASE, None, rng)
        per = {c: np.where(ytr == c)[0] for c in NEW}
        shot = {c: rng.choice(v, size=min(SHOTS, len(v)), replace=False) for c, v in per.items()}
        for mode in ('seq', 'step'):
            M2 = M1.copy(); t_inc = 0.0
            order = NEW if mode == 'seq' else [NEW]
            t0 = time.perf_counter()
            for step in order:
                cs = [step] if isinstance(step, int) else step
                idx = np.concatenate([shot[c] for c in cs])
                for c in cs:
                    v = Ftr[shot[c]].mean(0)
                    M2[c] = v / max(np.linalg.norm(v), 1e-9)
            t_inc = time.perf_counter() - t0
            Sa = Zte @ M2.T
            after_r = score(Sa, BASE, BASE, rng); after_f = score(Sa, BASE, None, rng)
            inc_f = score(Sa, NEW, None, rng); all_f = score(Sa, list(range(NC)), None, rng)
            drift = float(np.abs(M1[BASE] - M2[BASE]).sum())
            a4 = after_f['tie_random']; a5 = inc_f['tie_random']
            results.append(dict(base=BASE, new=NEW, mode=mode, rep=rep,
                M1_all=all_f, M4_base_full=after_f, M4_base_restricted=after_r, M5_inc=inc_f,
                M6_HA=float(2*a4*a5/(a4+a5)) if (a4+a5) > 0 else 0.0,
                base_before_full=before_f, base_before_restricted=before_r,
                M7_base_prototype_drift=drift, M9_t_base_s=t_base, M9_t_inc_s=t_inc))
    print(f"  taban={BASE} bitti", flush=True)

json.dump({'run': os.path.basename(A.run_dir), 'protocol': 'P2b-1 host NCM artimli',
           'ceil': CEIL, 'shots': SHOTS, 'n_repeats': A.repeats, 'runs': results},
          open(A.out, 'w'), indent=1)
print(f"  yazildi: {A.out}  ({len(results)} kosu)", flush=True)
