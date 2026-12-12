"""V6 F1.1/F1.4 — KESIFSEL omurga taramasi (PLAN_V3_ARENA §3.2). Yalniz SAMPLE gelistirme bolmeleri 0/1/2;
onay verisi okunmaz. Host NCM (kosinus), ayni ikili oznitelikler, novel_data.shots atislari, 10 tekrar.
D1 kurali: aday, B0'a gore yeni-sinif dogrulugunu >= +10 puan VE Acc(all)'i artirmali (bolme ortalamasi);
gecenler arasinda Acc(all) en yuksek olan secilir."""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import novel_data as nd

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='docs/paper/evidence/exploratory_v6/features')
ap.add_argument('--backbones', default='B0,B1'); ap.add_argument('--splits', default='0,1,2')
ap.add_argument('--ks', default='1,5,10'); ap.add_argument('--repeats', type=int, default=10)
ap.add_argument('--out', default='docs/paper/evidence/exploratory_v6/backbone_screen.json')
A = ap.parse_args()
nz = lambda M: M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-9)


def ncm(Z, meta, K, rep):
    Ftr, ytr, Fnp, ynp, Fte, yte = (Z[k].astype(np.float32) if k[0] == 'F' else Z[k]
                                    for k in ('Ftr', 'ytr', 'Fnp', 'ynp', 'Fte', 'yte'))
    NB, NN = meta['n_base'], meta['n_novel']
    M = np.zeros((NB + NN, Ftr.shape[1]), np.float32)
    for c in range(NB): M[c] = Ftr[ytr == c].mean(0)
    for c, idx in nd.shots(ynp, meta['seed'], rep, K).items(): M[NB + c] = Fnp[idx].mean(0)
    P = (nz(Fte) @ nz(M).T).argmax(1)
    b, n = yte < NB, yte >= NB
    acc = lambda m: float((P[m] == yte[m]).mean())
    return dict(all=acc(np.ones_like(b)), base=acc(b), novel=acc(n))


R = {}
for bb in A.backbones.split(','):
    for s in A.splits.split(','):
        f = f'{A.dir}/{bb}_s{s}.npz'; Z = np.load(f); meta = json.load(open(f[:-4] + '.json'))
        for K in map(int, A.ks.split(',')):
            v = [ncm(Z, meta, K, r) for r in range(A.repeats)]
            R.setdefault(bb, {}).setdefault(f'K{K}', {})[f's{s}'] = {k: float(np.mean([x[k] for x in v])) for k in v[0]}
        R[bb].setdefault('occupancy', {})[f's{s}'] = meta['occupancy_train']
        R[bb].setdefault('dim', meta['dim'])

summ = {bb: {K: {m: float(np.mean([R[bb][K][s][m] for s in R[bb][K]])) for m in ('all', 'base', 'novel')}
             for K in R[bb] if K.startswith('K')} for bb in R}
d1 = {}
for bb in R:
    if bb == 'B0': continue
    dn = [R[bb]['K5'][s]['novel'] - R['B0']['K5'][s]['novel'] for s in R[bb]['K5']]
    da = [R[bb]['K5'][s]['all'] - R['B0']['K5'][s]['all'] for s in R[bb]['K5']]
    d1[bb] = dict(d_novel_pts=[100 * x for x in dn], d_all_pts=[100 * x for x in da],
                  passes=bool(100 * np.mean(dn) >= 10 and np.mean(da) > 0))
passing = [bb for bb in d1 if d1[bb]['passes']]
choice = max(passing, key=lambda bb: summ[bb]['K5']['all']) if passing else None
out = dict(note='KESIFSEL; SAMPLE gelistirme 0/1/2; host NCM; D1 = K5 step', per_split=R, mean=summ, D1=d1, D1_choice=choice)
os.makedirs(os.path.dirname(A.out), exist_ok=True); tmp = A.out + '.tmp'
json.dump(out, open(tmp, 'w'), indent=1); os.replace(tmp, A.out)
for bb in summ:
    print(bb, R[bb]['dim'], {K: {m: round(100 * v, 1) for m, v in summ[bb][K].items()} for K in summ[bb]})
print('D1', json.dumps(d1), '-> secim', choice)
