"""V6 F5.5 — host FSCIL taban cizgileri ve cip-NCM acigi ayristirmasi (PLAN_V3_ARENA §3.5).
Girdi: extract_features_v6.py ciktisi (ikili oznitelik) — cip koluyla AYNI oznitelikler, AYNI atislar (novel_data.shots).
Yontemler (hepsi host'ta, egitimsiz):
  ncm      : kosinus NCM (mevcut taban cizgisi)
  cl2n     : merkezle (taban egitim ortalamasi) + L2 normalize, sonra NCM (SimpleShot CL2N)
  teen     : TEEN (Wang ve ark. NeurIPS 2023) — yeni prototipler taban prototiplerine dogru kalibre;
             alpha=0.5, tau=16 (makalenin miniImageNet/CUB degerleri, TARAMA YOK)
  binproto : ikili prototip emulasyonu — sinif ortalamasinin en yuksek W biti = 1, skor = popcount(x AND proto)
             (cip kuralinin host emulasyonu; ayristirma: ncm -> binproto = temsil kaybi, binproto -> cip = kural kaybi)
Skorlama: bag-rastgele dogruluk (cip koluyla ayni); Acc(all), taban, yeni, HA."""
import os, sys, json, argparse, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import novel_data as nd

N_TIE = 20
ap = argparse.ArgumentParser()
ap.add_argument('features'); ap.add_argument('--out', required=True)
ap.add_argument('--w', default='30', help="binproto icin W: tamsayi ya da 'vendor'")
ap.add_argument('--repeats', type=int, default=10); ap.add_argument('--rep-offset', type=int, default=0)
ap.add_argument('--cases', default='1s,5s,10s,5q')
ap.add_argument('--fixed-order', action='store_true', help="'q' oturumlari yeni-sinif listesinin SABIT sirasiyla (MSTAR-FSCIL, FCPC Tablo 1)")
ap.add_argument('--aug-shots', action='store_true', help='yeni-sinif prototipi = atislar + Fnp_aug kopyalarinin ortalamasi (cip F koluyla adil kiyas)')
ap.add_argument('--teen-alpha', type=float, default=0.5); ap.add_argument('--teen-tau', type=float, default=16.0)
A = ap.parse_args()

Z = np.load(A.features); meta = json.load(open(A.features[:-4] + '.json'))
Ftr, ytr, Fnp, ynp0, Fte, yte = (Z[k] for k in ('Ftr', 'ytr', 'Fnp', 'ynp', 'Fte', 'yte'))
Ftr, Fnp, Fte = (x.astype(np.float32) for x in (Ftr, Fnp, Fte))
NB, NN = meta['n_base'], meta['n_novel']; NC = NB + NN; SEED = meta['seed']
BASE = list(range(NB)); NOVEL = list(range(NB, NC))
W = int(np.floor(1.2 * np.median(Ftr.sum(1)))) if A.w == 'vendor' else int(A.w)
nz = lambda M: M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9)
mu = Ftr.mean(0)


def evaluate(S, rng, seen):
    out = {}
    for name, cls in (('base', BASE), ('novel', [c for c in NOVEL if c in seen]), ('all', seen)):
        m = np.isin(yte, cls); P = S[m][:, :max(seen) + 1]; y = yte[m]
        ismax = (P == P.max(1, keepdims=True))
        out[name] = float(np.mean([((rng.random(P.shape) * ismax).argmax(1) == y).mean() for _ in range(N_TIE)]))
    out['HA'] = float(2 * out['base'] * out['novel'] / (out['base'] + out['novel'])) if out['base'] + out['novel'] > 0 else 0.0
    return out


def binproto(M):
    B = np.zeros_like(M)
    for c in range(len(M)):
        if M[c].any(): B[c, np.argsort(-M[c], kind='stable')[:W]] = 1
    return B


def scores(method, M, seen):
    Mc = M.copy()
    if method == 'teen':
        Pb = nz(Mc[BASE])
        for c in [c for c in seen if c >= NB]:
            s = A.teen_tau * (nz(Mc[c:c + 1]) @ Pb.T)[0]; w = np.exp(s - s.max()); w /= w.sum()
            Mc[c] = A.teen_alpha * nz(Mc[c:c + 1])[0] + (1 - A.teen_alpha) * (w @ Pb)
        return nz(Fte) @ nz(Mc).T
    if method == 'cl2n':
        return nz(Fte - mu) @ nz(Mc - mu).T
    if method == 'binproto':
        return Fte @ binproto(Mc).T
    return nz(Fte) @ nz(Mc).T


METHODS = ('ncm', 'cl2n', 'teen', 'binproto')
res = []
for rep in range(A.rep_offset, A.rep_offset + A.repeats):
    for K, mode in [(int(c[:-1]), 'step' if c[-1] == 's' else 'seq') for c in A.cases.split(',')]:
        sh = {c + NB: v for c, v in nd.shots(ynp0, SEED, rep, K).items()}
        sessions = [NOVEL] if mode == 'step' else [[NOVEL[i]] for i in (range(NN) if A.fixed_order else nd.seq_order(SEED, rep, NN))]
        row = dict(rep=rep, K=K, mode=mode)
        for meth in METHODS:
            rng = np.random.default_rng([SEED, 7000, rep, K, mode == 'seq'])
            M = np.zeros((NC, Ftr.shape[1]), np.float32)
            for c in BASE: M[c] = Ftr[ytr == c].mean(0)
            seen, sess_out = list(BASE), []
            S0 = scores(meth, M, seen); m0 = np.isin(yte, BASE)
            before = float(np.mean([((rng.random(S0[m0][:, :NB].shape) * (S0[m0][:, :NB] == S0[m0][:, :NB].max(1, keepdims=True))).argmax(1) == yte[m0]).mean() for _ in range(N_TIE)]))
            for sess in sessions:
                for c in sess:
                    M[c] = (np.concatenate([Fnp[sh[c]], Z['Fnp_aug'][sh[c]].reshape(-1, Fnp.shape[1]).astype(np.float32)]).mean(0)
                            if A.aug_shots else Fnp[sh[c]].mean(0))
                seen = seen + sess
                sess_out.append(evaluate(scores(meth, M, seen), rng, seen))
            row[meth] = dict(before=before, sessions=sess_out, final=sess_out[-1])
        res.append(row)

summ = {m: {f'K{K}_{md}': {k: float(np.mean([r[m]['final'][k] for r in res if r['K'] == K and r['mode'] == md]))
                            for k in ('all', 'base', 'novel', 'HA')}
            for K, md in sorted({(r['K'], r['mode']) for r in res})} for m in METHODS}
out = dict(features=os.path.abspath(A.features), feature_meta=meta, aug_shots=A.aug_shots, W_binproto=W, teen=dict(alpha=A.teen_alpha, tau=A.teen_tau),
           n_repeats=A.repeats, summary=summ, runs=res)
d = os.path.dirname(os.path.abspath(A.out)); os.makedirs(d, exist_ok=True)
fd, tmp = tempfile.mkstemp(dir=d, suffix='.json'); os.close(fd); json.dump(out, open(tmp, 'w'), indent=1); os.replace(tmp, A.out)
for m in METHODS:
    print(f"{m:9s}", {k: f"all {100*v['all']:.1f} yeni {100*v['novel']:.1f}" for k, v in summ[m].items()})
