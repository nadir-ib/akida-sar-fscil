"""P2 (A1 unutma) onaylayici kosu — FROZEN_PROTOCOL_V2.md.

Tasarim:
  Taban oturum : known kumesinden 3 sinif, TAM egitim verisi
  Artimli      : kalan 2 sinif, 1-way 5-shot
                   mode='seq'  -> iki ayri oturum (siralı)
                   mode='step' -> tek oturumda ikisi birden
  Tum C(5,3)=10 kombinasyon enumerate edilir (orneklenmez)
  Oturum basina 10 tekrar (V1 K4'un 5'ini asar, A2'yi de kapatir)
  Iki LC kolu ayri: learning_competition = 0.0 ve 0.1   (risk R8)

Model: P1'de secilen C-lite tavani kullanilir (V2 kosu sirasi P1 -> P2).

M7 (I3a): taban noronlarinin agirlik Hamming mesafesi ve threshold_learning farki.
          Olcut IKILI: tam olarak 0, yoksa iddia duser.
"""
import os, sys, json, time, argparse, itertools
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida
from akida import FullyConnected, AkidaUnsupervised

SHOTS = 5
N_TIE_DRAWS = 20

ap = argparse.ArgumentParser()
ap.add_argument('run_dir')
ap.add_argument('--clite', required=True, help='P1 sonucu json (secilen tavan buradan)')
ap.add_argument('--repeats', type=int, default=10)
ap.add_argument('--out', required=True)
A = ap.parse_args()

m = json.load(open(A.run_dir + '/manifest.json')); C = m['config']
KN, NPC, W, SEED = C['known'], C['npc'], C['num_weights'], C['seed']
NC = len(KN)
CEIL = json.load(open(A.clite))['chosen_ceil']
d = np.load(A.run_dir + '/arrays.npz')
Xtr, ytr, Xte, yte = d['Xtr'], d['ytr'], d['Xte'], d['yte']
dev = akida.devices()[0]

# ---- tek donusum, tek esleme; sonra yalniz edge katmani degistirilir ----
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(A.run_dir + '/model_quant.h5')
    L = [l for l in q.layers if l.name == 'spikegen_relu'][0]
    L.max_value_ = tf.constant(CEIL, dtype=tf.float32)
    L.step_ = tf.constant(CEIL / float(L.levels), dtype=tf.float32)
    ak = convert(q)
ak.map(dev, hw_only=True); ak.pop_layer(); ak.map(dev, hw_only=True)
print(f"[{os.path.basename(A.run_dir)}] tavan={CEIL} (P1), {NC} sinif, NPC={NPC}, W={W}", flush=True)


def blocks(X):
    return ak.forward(X).reshape(len(X), NC, NPC).max(2)


def score(Pfull, classes, restrict, rng):
    """Onceden hesaplanmis (N, NC) potansiyel tensorunden okur — ek ileri gecis YOK."""
    msk = np.isin(yte, classes)
    P = Pfull[msk]
    sel = np.arange(NC) if restrict is None else np.asarray(restrict)
    P = P[:, sel]
    ismax = (P == P.max(1, keepdims=True))
    draws = [float((sel[(rng.random(P.shape) * ismax).argmax(1)] == yte[msk]).mean())
             for _ in range(N_TIE_DRAWS)]
    return {'argmax': float((sel[P.argmax(1)] == yte[msk]).mean()),
            'tie_random': float(np.mean(draws)),
            'tie_fraction': float((ismax.sum(1) > 1).mean()), 'n': int(msk.sum())}


def snapshot():
    return (np.array(ak.layers[-1].get_variable('weights')),
            np.array(ak.layers[-1].get_variable('threshold_learning')))


def fit_idx(idx, rng):
    idx = idx[rng.permutation(len(idx))]
    t0 = time.perf_counter(); ak.fit(Xtr[idx], ytr[idx].astype(np.int32))
    return time.perf_counter() - t0


results = []
combos = list(itertools.combinations(range(NC), 3))
for BASE in combos:
    BASE = list(BASE); NEW = [c for c in range(NC) if c not in BASE]
    for LC in (0.0, 0.1):
        for rep in range(A.repeats):
            rng = np.random.default_rng(SEED + 7 + rep)
            for mode in ('seq', 'step'):
                if len(ak.layers) and ak.layers[-1].name == 'edge':
                    ak.pop_layer()
                ak.add(FullyConnected(name='edge', units=NC * NPC, activation=False))
                ak.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC,
                                                       learning_competition=LC))
                ak.map(dev, hw_only=True)

                # --- taban oturum: 3 sinif, tam veri ---
                ib = np.where(np.isin(ytr, BASE))[0]
                t_base = fit_idx(ib, rng)
                W1, T1 = snapshot()
                Pb = blocks(Xte)                    # TEK ileri gecis
                before_r = score(Pb, BASE, BASE, rng)   # taban bloklarina kisitli
                before_f = score(Pb, BASE, None, rng)   # 5-yonlu

                # --- artimli oturum(lar): 2 sinif, 5-atis ---
                per = {c: np.where(ytr == c)[0] for c in NEW}
                shot = {c: rng.choice(v, size=min(SHOTS, len(v)), replace=False)
                        for c, v in per.items()}
                t_inc = 0.0
                if mode == 'seq':
                    for c in NEW:
                        t_inc += fit_idx(shot[c], rng)
                else:
                    t_inc += fit_idx(np.concatenate([shot[c] for c in NEW]), rng)
                W2, T2 = snapshot()

                Pa = blocks(Xte)                    # TEK ileri gecis
                after_r = score(Pa, BASE, BASE, rng)
                after_f = score(Pa, BASE, None, rng)
                inc_f = score(Pa, NEW, None, rng)
                all_f = score(Pa, list(range(NC)), None, rng)

                # --- M7: taban noronlarinda degisim ---
                bu = [u for u in range(NC * NPC) if (u // NPC) in BASE]
                nu = [u for u in range(NC * NPC) if (u // NPC) in NEW]
                chg = (W1 != W2)
                ham_base = int(sum(int(chg[..., u].sum()) for u in bu))
                ham_new = int(sum(int(chg[..., u].sum()) for u in nu))
                thr_base = float(np.abs(T1.ravel()[bu] - T2.ravel()[bu]).sum())

                a4 = after_f['tie_random']; a5 = inc_f['tie_random']
                results.append(dict(
                    base=BASE, new=NEW, lc=LC, mode=mode, rep=rep,
                    M1_all=all_f, M4_base_full=after_f, M4_base_restricted=after_r,
                    M5_inc=inc_f, M6_HA=float(2*a4*a5/(a4+a5)) if (a4+a5) > 0 else 0.0,
                    base_before_full=before_f, base_before_restricted=before_r,
                    M7_hamming_base=ham_base, M7_hamming_new=ham_new, M7_thr_delta_base=thr_base,
                    M9_t_base_s=t_base, M9_t_inc_s=t_inc,
                    n_shots=int(sum(len(v) for v in shot.values()))))
    done = len([r for r in results if r['base'] == BASE])
    print(f"  taban={BASE} bitti ({done} kosu)", flush=True)

json.dump({'run': os.path.basename(A.run_dir), 'protocol': 'FROZEN_PROTOCOL_V2 P2',
           'ceil': CEIL, 'shots': SHOTS, 'n_repeats': A.repeats, 'n_combos': len(combos),
           'config': {'W': W, 'NPC': NPC, 'seed': SEED, 'known': KN},
           'runs': results}, open(A.out, 'w'), indent=1)
print(f"  yazildi: {A.out}  ({len(results)} kosu)", flush=True)
