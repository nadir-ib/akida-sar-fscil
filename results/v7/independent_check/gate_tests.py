"""R-17 checks: known-answer tie test, injected faults must move the numbers; independent NCM(aug) rebuild from features."""
import json, numpy as np, sys
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/docs/paper/evidence/v7/independent_check')
ROOT = '/home/umut/DEV/Radar-Classification'
def tie_credit(S, y):
    S = S.astype(np.float64); ism = S == S.max(1, keepdims=True)
    return ism[np.arange(len(y)), y] / ism.sum(1)
# known answers
S = np.array([[1, 1, 0], [2, 0, 0], [0, 3, 3], [5, 5, 5]], float); y = np.array([0, 1, 1, 2])
print('tie known-answer', tie_credit(S, y).tolist(), 'expected [0.5, 0, 0.5, 1/3]')
# injection 1: first-index argmax for chip, fold 0
y = np.load(f'{ROOT}/runs_v7/EOC_f0/feat/f_clite.npz')['yte']; new = y >= 35
z = np.load(f'{ROOT}/runs_v7/EOC_f0/arms/F_scores.npz')
tc = np.mean([100*tie_credit(z[f'r{r}_K5_acq'], y)[new].mean() for r in range(30)])
am = np.mean([100*(z[f'r{r}_K5_acq'].argmax(1) == y)[new].mean() for r in range(30)])
print(f'fold0 chip new: tie-credit {tie_credit and tc:.6f} vs first-index argmax {am:.6f} (diff {tc-am:+.6f})')
# injection 2: wrong label offset (base=34) must change the value
new2 = y >= 34
tc2 = np.mean([100*tie_credit(z[f'r{r}_K5_acq'], y)[new2].mean() for r in range(30)])
print(f'fold0 chip new with base boundary 34: {tc2:.6f}')
# Independent NCM(aug) rebuild from binary features (cosine class means): try to reproduce stored host scores
f = np.load(f'{ROOT}/runs_v7/EOC_f0/feat/f_clite.npz')
d = json.load(open(f'{ROOT}/runs_v7/EOC_f0/host/host_aug.json'))
Ftr, ytr = f['Ftr'].astype(np.float64), f['ytr']
Fte = f['Fte'].astype(np.float64)
base_means = np.stack([Ftr[ytr == c].mean(0) for c in range(35)])
zh = np.load(f'{ROOT}/runs_v7/EOC_f0/host/host_aug_scores.npz')
def ncm_scores(shots, variant):
    protos = [base_means]
    for c in range(35, 40):
        idx = shots[str(c)]
        V = np.concatenate([f['Fnp'][idx], f['Fnp_aug'][idx].reshape(-1, 2048)]).astype(np.float64)
        protos.append(V.mean(0, keepdims=True))
    P = np.concatenate(protos)
    Pn = P/np.linalg.norm(P, axis=1, keepdims=True)
    Xn = Fte/np.maximum(np.linalg.norm(Fte, axis=1, keepdims=True), 1e-12)
    return Xn @ Pn.T
res = {}
for Kq in (1, 5):
    runs = [r for r in d['runs'] if r['K'] == Kq and r['mode'] == 'step' and r['shot_mode'] == 'acq']
    vals = []
    for run in runs[:30]:
        S = ncm_scores(run['shots'], 0)
        vals.append(100*tie_credit(S, y)[new].mean())
        if Kq == 5 and run['rep'] == 0:
            Ss = zh['ncm__r0_K5_acq']
            print('K5 r0 rebuilt vs stored: max|diff| =', np.abs(S - Ss).max(), ' argmax agreement =', (S.argmax(1) == Ss.argmax(1)).mean())
    js = [100*r['sessions'][-1]['test30']['ncm']['new']['exp'] for r in runs]
    print(f'K{Kq} fold0 host NCM new: rebuilt {np.mean(vals):.6f}  json {np.mean(js):.6f}  per-repeat max|diff| {np.abs(np.array(vals)-np.array(js)).max():.3e}')
