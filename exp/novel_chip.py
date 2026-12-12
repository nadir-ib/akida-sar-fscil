"""P6 — cip + host NCM, gercekten gorulmemis siniflar. FROZEN_PROTOCOL_V3_P6.md.
Etiketler: bilinen 0..4, bilinmeyen (yeni) 5..9. 10 sinif x NPC noron."""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, tensorflow as tf
import novel_data as nd
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida
from akida import FullyConnected, AkidaUnsupervised

N_TIE = 20
ap = argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--clite', required=True)
ap.add_argument('--repeats', type=int, default=10); ap.add_argument('--out', required=True)
ap.add_argument('--rep-offset', type=int, default=0)
ap.add_argument('--npc', type=int, default=None, help='KESIFSEL: NPC override')
ap.add_argument('--cases', default='1s,5s,10s,5q')
A = ap.parse_args()

D = nd.load(A.run_dir); C = D['C']
NPC, W, SEED, LC = (A.npc or C['npc']), C['num_weights'], C['seed'], C['learning_competition']
NB, NN = len(D['KN']), len(D['UN']); NC = NB + NN
CEIL = json.load(open(A.clite))['chosen_ceil']
Xtr, ytr = D['Xtr'], D['ytr']
Xnp, ynp = D['Xnp'], D['ynp'] + NB
Xte_all = np.concatenate([D['Xte'], D['Xun']]); yte_all = np.concatenate([D['yte'], D['yun'] + NB])
BASE = list(range(NB)); NOVEL = list(range(NB, NC))
dev = akida.devices()[0]
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(A.run_dir + '/model_quant.h5')
    L = [l for l in q.layers if l.name == 'spikegen_relu'][0]
    L.max_value_ = tf.constant(CEIL, dtype=tf.float32)
    L.step_ = tf.constant(CEIL / float(L.levels), dtype=tf.float32)
    ak = convert(q)
ak.map(dev, hw_only=True); ak.pop_layer(); ak.map(dev, hw_only=True)
F = lambda X: ak.forward(X).reshape(len(X), -1).astype(np.float32)
Ftr, Fnp, Fte = F(Xtr), F(Xnp), F(Xte_all)
nz = lambda M: M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9)
Zte = nz(Fte)
print(f"[{os.path.basename(A.run_dir)}] tavan {CEIL}, taban {NB} + yeni {NN} sinif, "
      f"yeni havuz {len(Xnp)}, test {len(yte_all)}", flush=True)


def evaluate(S, rng, seen):
    """S: (N, NC) skor. Yalniz 'seen' siniflarin test ornekleri; tahmin tum NC sinif arasinda."""
    out = {}
    for name, cls in (('base', BASE), ('novel', [c for c in NOVEL if c in seen]), ('all', seen)):
        if not cls: continue
        m = np.isin(yte_all, cls); P = S[m]; y = yte_all[m]
        ismax = (P == P.max(1, keepdims=True))
        out[name] = {'argmax': float((P.argmax(1) == y).mean()),
                     'tie_random': float(np.mean([((rng.random(P.shape) * ismax).argmax(1) == y).mean()
                                                  for _ in range(N_TIE)])),
                     'n': int(m.sum())}
    if 'novel' in out:
        b, n = out['base']['tie_random'], out['novel']['tie_random']
        out['HA'] = float(2 * b * n / (b + n)) if b + n > 0 else 0.0
    return out


def fresh():
    if len(ak.layers) and ak.layers[-1].name == 'edge': ak.pop_layer()
    ak.add(FullyConnected(name='edge', units=NC * NPC, activation=False))
    ak.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC))
    ak.map(dev, hw_only=True)


def chip_scores():
    return ak.forward(Xte_all).reshape(len(Xte_all), NC, NPC).max(2).astype(np.float32)


def snap():
    return (np.array(ak.layers[-1].get_variable('weights')),
            np.array(ak.layers[-1].get_variable('threshold_learning')))


base_units = [u for u in range(NC * NPC) if u // NPC in BASE]
res = []
for rep in range(A.rep_offset, A.rep_offset + A.repeats):
    for K, mode in [(int(c[:-1]), 'step' if c[-1] == 's' else 'seq') for c in A.cases.split(',')]:
        sh = nd.shots(D['ynp'], SEED, rep, K)                   # yeni-sinif indeksleri 0..4
        sh = {c + NB: v for c, v in sh.items()}
        rng = np.random.default_rng([SEED, 7000, rep, K, mode == 'seq'])
        # ---------------- CIP ----------------
        fresh()
        pm = np.random.default_rng([SEED, 7, rep]).permutation(len(Xtr))
        t0 = time.perf_counter(); ak.fit(Xtr[pm], ytr[pm].astype(np.int32)); t_base = time.perf_counter() - t0
        W1, T1 = snap()
        chip_before = evaluate(chip_scores(), rng, BASE)
        sessions = [NOVEL] if mode == 'step' else [[NOVEL[i]] for i in nd.seq_order(SEED, rep, NN)]
        chip_sess, t_inc = [], 0.0
        seen = list(BASE)
        for sess in sessions:
            idx = np.concatenate([sh[c] for c in sess]); idx = idx[rng.permutation(len(idx))]
            t0 = time.perf_counter(); ak.fit(Xnp[idx], ynp[idx].astype(np.int32)); t_inc += time.perf_counter() - t0
            seen = seen + sess
            chip_sess.append(evaluate(chip_scores(), rng, seen))
        W2, T2 = snap()
        ham = int(sum(int((W1 != W2)[..., u].sum()) for u in base_units))
        thr = float(np.abs(T1.ravel()[base_units] - T2.ravel()[base_units]).sum())
        trained = [int((T2.ravel()[c*NPC:(c+1)*NPC] > 0).sum()) for c in range(NC)]  # sinif basina egitilmis noron
        # ---------------- NCM (ayni oznitelikler, ayni atislar) ----------------
        M = np.zeros((NC, Ftr.shape[1]), np.float32)
        for c in BASE: M[c] = Ftr[ytr == c].mean(0)
        ncm_before = evaluate(Zte @ nz(M).T, rng, BASE)
        ncm_sess = []; seen = list(BASE); t0 = time.perf_counter(); tn = 0.0
        for sess in sessions:
            t0 = time.perf_counter()
            for c in sess: M[c] = Fnp[sh[c]].mean(0)
            tn += time.perf_counter() - t0
            seen = seen + sess
            ncm_sess.append(evaluate(Zte @ nz(M).T, rng, seen))
        res.append(dict(rep=rep, K=K, mode=mode, order=[s[0] for s in sessions] if mode == 'seq' else None,
                        chip=dict(before=chip_before, sessions=chip_sess, final=chip_sess[-1],
                                  hamming_base=ham, thr_delta_base=thr, trained_per_class=trained, t_base_s=t_base, t_inc_s=t_inc),
                        ncm=dict(before=ncm_before, sessions=ncm_sess, final=ncm_sess[-1], t_inc_s=tn)))
        f = res[-1]
        print(f"  rep{rep} K={K:2d} {mode:4s} | CIP taban {f['chip']['final']['base']['tie_random']:.3f} "
              f"yeni {f['chip']['final']['novel']['tie_random']:.3f} HA {f['chip']['final']['HA']:.3f} ham {ham} | "
              f"NCM taban {f['ncm']['final']['base']['tie_random']:.3f} yeni {f['ncm']['final']['novel']['tie_random']:.3f} "
              f"HA {f['ncm']['final']['HA']:.3f}", flush=True)

json.dump({'run': os.path.basename(A.run_dir), 'protocol': 'FROZEN_PROTOCOL_V3_P6 (md5 4b0bf69c)',
           'ceil': CEIL, 'NPC': NPC, 'W': W, 'LC': LC, 'n_base': NB, 'n_novel': NN,
           'known': D['KN'], 'unknown': D['UN'], 'n_repeats': A.repeats, 'runs': res},
          open(A.out, 'w'), indent=1)
print(f"  yazildi: {A.out} ({len(res)} satir)", flush=True)
