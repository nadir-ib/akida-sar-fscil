"""V6 F0.3 — FSCIL cip + host NCM, omurgadan bagimsiz: extract_features_v6.py ciktisi (ikili oznitelik)
uzerinde edge-only (InputData 1-bit + FullyConnected) modelle cipte ogrenir.
Esdegerlik: docs/paper/evidence/exploratory_v6/edge_equiv_s0.json (eski yolla ayni, cip belirlenimsizligi icinde).
Mantik novel_chip.py (FROZEN_PROTOCOL_V3_P6) ile ayni: atislar novel_data.shots, sira novel_data.seq_order,
bag-rastgele degerlendirme. Eklenenler: --npc rule, --w vendor, --save-preds, atomik yazim, Acc(all) her yerde."""
import os, sys, json, time, argparse, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import novel_data as nd
import akida
from akida import InputData, FullyConnected, AkidaUnsupervised

N_TIE = 20
ap = argparse.ArgumentParser()
ap.add_argument('features', help='extract_features_v6.py npz')
ap.add_argument('--out', required=True)
ap.add_argument('--npc', default='10', help="tamsayi ya da 'rule' = max(1, K//2) (yalniz yeni-sinif oturumu icin degil, TUM katman)")
ap.add_argument('--w', default='30', help="tamsayi ya da 'vendor' = floor(1.2 x medyan aktif bit, taban egitim)")
ap.add_argument('--lc', type=float, default=0.1)
ap.add_argument('--repeats', type=int, default=10); ap.add_argument('--rep-offset', type=int, default=0)
ap.add_argument('--cases', default='1s,5s,10s,5q')
ap.add_argument('--fixed-order', action='store_true', help="'q' oturumlari yeni-sinif listesinin SABIT sirasiyla (MSTAR-FSCIL, FCPC Tablo 1)")
ap.add_argument('--save-preds', action='store_true', help='son oturum cip ve NCM skorlarini npz olarak sakla')
ap.add_argument('--aug-shots', action='store_true', help='F2.2 P1: yeni-sinif atislarini Fnp_aug kopyalariyla cogalt (taban NPC degismez)')
ap.add_argument('--calib', action='store_true', help='F2.2 P2: blok oz-kalibrasyonu okumasini da raporla (host argmax; ek egitim yok)')
A = ap.parse_args()

Z = np.load(A.features); meta = json.load(open(A.features[:-4] + '.json'))
Ftr, ytr, Fnp, ynp0, Fte, yte = (Z[k] for k in ('Ftr', 'ytr', 'Fnp', 'ynp', 'Fte', 'yte'))
NB, NN = meta['n_base'], meta['n_novel']; NC = NB + NN; DIM = Ftr.shape[1]; SEED = meta['seed']
ynp = ynp0 + NB
BASE = list(range(NB)); NOVEL = list(range(NB, NC))
W = int(np.floor(1.2 * np.median(Ftr.sum(1)))) if A.w == 'vendor' else int(A.w)
npc_of = (lambda K: max(1, K // 2)) if A.npc == 'rule' else (lambda K: int(A.npc))
dev = akida.devices()[0]
X4 = lambda F: F.reshape(len(F), 1, 1, DIM)
nz = lambda M: M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9)
Zte = nz(Fte.astype(np.float32))
print(f"[{meta['run']} {meta['backbone']}] dim {DIM} W {W} NPC {A.npc} LC {A.lc} taban {NB} yeni {NN} test {len(yte)}", flush=True)


def evaluate(S, rng, seen):
    out = {}
    for name, cls in (('base', BASE), ('novel', [c for c in NOVEL if c in seen]), ('all', seen)):
        if not cls: continue
        m = np.isin(yte, cls); P = S[m]; y = yte[m]
        ismax = (P == P.max(1, keepdims=True))
        out[name] = {'argmax': float((P.argmax(1) == y).mean()),
                     'tie_random': float(np.mean([((rng.random(P.shape) * ismax).argmax(1) == y).mean()
                                                  for _ in range(N_TIE)])),
                     'n': int(m.sum())}
    if 'novel' in out:
        b, n = out['base']['tie_random'], out['novel']['tie_random']
        out['HA'] = float(2 * b * n / (b + n)) if b + n > 0 else 0.0
    return out


def fresh(npc):
    m = akida.Model()
    m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
    m.add(FullyConnected(units=NC * npc, activation=False, name='edge'))
    m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=A.lc))
    m.map(dev, hw_only=True)
    assert len(m.sequences) == 1 and len(m.sequences[0].passes) == 1
    return m


res, preds = [], {}
for rep in range(A.rep_offset, A.rep_offset + A.repeats):
    for K, mode in [(int(c[:-1]), 'step' if c[-1] == 's' else 'seq') for c in A.cases.split(',')]:
        NPC = npc_of(K)
        sh = {c + NB: v for c, v in nd.shots(ynp0, SEED, rep, K).items()}
        rng = np.random.default_rng([SEED, 7000, rep, K, mode == 'seq'])
        scores = lambda m: m.forward(X4(Fte)).reshape(len(Fte), NC, NPC).max(2).astype(np.float32)
        # ---------------- CIP ----------------
        m = fresh(NPC)
        pm = np.random.default_rng([SEED, 7, rep]).permutation(len(Ftr))
        t0 = time.perf_counter(); m.fit(X4(Ftr[pm]), ytr[pm].astype(np.int32)); t_base = time.perf_counter() - t0
        W1 = np.array(m.layers[-1].get_variable('weights')); T1 = np.array(m.layers[-1].get_variable('threshold_learning'))
        chip_before = evaluate(scores(m), rng, BASE)
        sessions = [NOVEL] if mode == 'step' else [[NOVEL[i]] for i in (range(NN) if A.fixed_order else nd.seq_order(SEED, rep, NN))]
        chip_sess, t_inc, seen = [], 0.0, list(BASE)
        for sess in sessions:
            idx = np.concatenate([sh[c] for c in sess]); idx = idx[rng.permutation(len(idx))]
            Xs, ys = Fnp[idx], ynp[idx]
            if A.aug_shots:
                Xs = np.concatenate([Xs, Z['Fnp_aug'][idx].reshape(-1, DIM)]); ys = np.concatenate([ys, np.repeat(ynp[idx], Z['Fnp_aug'].shape[1])])
                o = rng.permutation(len(ys)); Xs, ys = Xs[o], ys[o]
            t0 = time.perf_counter(); m.fit(X4(Xs), ys.astype(np.int32)); t_inc += time.perf_counter() - t0
            seen = seen + sess; S_chip = scores(m)
            chip_sess.append(evaluate(S_chip, rng, seen))
        calib = None
        if A.calib:
            # P2: skor_c = blok-max_c - medyan(sinif c'nin KENDI egitim orneklerindeki blok-c potansiyeli)
            # taban: taban egitim dilimi; yeni: o tekrarin atislari. Test etiketleri kullanilmaz.
            off = np.zeros(NC, np.float32)
            Sb = m.forward(X4(Ftr)).reshape(len(Ftr), NC, NPC).max(2)
            for c in BASE: off[c] = np.median(Sb[ytr == c, c])
            for c in NOVEL:
                Sn = m.forward(X4(Fnp[sh[c]])).reshape(len(sh[c]), NC, NPC).max(2); off[c] = np.median(Sn[:, c])
            calib = evaluate(S_chip - off[None, :], rng, seen)
        W2 = np.array(m.layers[-1].get_variable('weights')); T2 = np.array(m.layers[-1].get_variable('threshold_learning'))
        base_units = [u for u in range(NC * NPC) if u // NPC in BASE]
        ham = int(sum(int((W1 != W2)[..., u].sum()) for u in base_units))
        trained = [int((T2.ravel()[c * NPC:(c + 1) * NPC] > 0).sum()) for c in range(NC)]
        # ---------------- NCM (ayni oznitelikler, ayni atislar) ----------------
        M = np.zeros((NC, DIM), np.float32)
        for c in BASE: M[c] = Ftr[ytr == c].mean(0)
        ncm_before = evaluate(Zte @ nz(M).T, rng, BASE)
        ncm_sess, seen, tn = [], list(BASE), 0.0
        for sess in sessions:
            t0 = time.perf_counter()
            for c in sess: M[c] = Fnp[sh[c]].mean(0)
            tn += time.perf_counter() - t0
            seen = seen + sess; S_ncm = Zte @ nz(M).T
            ncm_sess.append(evaluate(S_ncm, rng, seen))
        res.append(dict(rep=rep, K=K, mode=mode, NPC=NPC, order=[s[0] for s in sessions] if mode == 'seq' else None,
                        chip=dict(before=chip_before, sessions=chip_sess, final=chip_sess[-1], calib_final=calib, hamming_base=ham,
                                  trained_per_class=trained, t_base_s=t_base, t_inc_s=t_inc),
                        ncm=dict(before=ncm_before, sessions=ncm_sess, final=ncm_sess[-1], t_inc_s=tn)))
        if A.save_preds:
            preds[f'chip_r{rep}_K{K}_{mode}'] = S_chip.astype(np.float16)
            preds[f'ncm_r{rep}_K{K}_{mode}'] = S_ncm.astype(np.float16)
        f = res[-1]['chip']['final']; g = res[-1]['ncm']['final']
        print(f"  rep{rep} K={K:2d} {mode:4s} NPC {NPC:2d} | CIP all {f['all']['tie_random']:.3f} taban {f['base']['tie_random']:.3f} "
              f"yeni {f['novel']['tie_random']:.3f} | NCM all {g['all']['tie_random']:.3f} yeni {g['novel']['tie_random']:.3f}", flush=True)


def atomic(path, write):
    d = os.path.dirname(os.path.abspath(path)); os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=os.path.splitext(path)[1]); os.close(fd)
    write(tmp); os.replace(tmp, path)


out = {'features': os.path.abspath(A.features), 'feature_meta': meta, 'W': W, 'w_mode': A.w, 'npc_mode': A.npc,
       'LC': A.lc, 'n_repeats': A.repeats, 'rep_offset': A.rep_offset, 'akida': akida.__version__, 'runs': res}
atomic(A.out, lambda p: json.dump(out, open(p, 'w'), indent=1))
if A.save_preds:
    atomic(A.out[:-5] + '_preds.npz', lambda p: np.savez_compressed(p, yte=yte, **preds))
print(f"  yazildi: {A.out} ({len(res)} satir)", flush=True)
