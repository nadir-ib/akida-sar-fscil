"""VERIFIER: calibration/test disjointness. (1) manifest file names: train+val vs test30 per class and across classes;
(2) pixel-level SHA1 of Xtr/Xva vs Xte (arrays.npz); (3) binary feature rows Fva/Ftr identical to any Fte row (count only:
identical binary codes can occur for different images); (4) offsets b in calib.json reproduced from TUNE keys only (see
vp27_pseudo_scores.py Guard) -> reported by vp27_compare.py."""
import json, hashlib, numpy as np
from multiprocessing import Pool
RUNS = '/home/umut/DEV/Radar-Classification/runs_v7'
def work(f):
    M = json.load(open(f'{RUNS}/manifests/EOC_f{f}.json'))
    trv, te, ntr, nva, nte = set(), set(), 0, 0, 0
    for c, e in M['classes'].items():
        trv |= {(c, x) for x in e.get('train', []) + e.get('val', []) + e.get('pool', [])}; te |= {(c, x) for x in e['test30']}
        ntr += len(e.get('train', [])); nva += len(e.get('val', [])); nte += len(e['test30'])
    name_overlap = len({x for _, x in trv} & {x for _, x in te})
    A = np.load(f'{RUNS}/EOC_f{f}/arrays.npz')
    h = lambda X: {hashlib.sha1(x.tobytes()).hexdigest() for x in X}
    htr, hva, hte = h(A['Xtr']), h(A['Xva']), h(A['Xte'])
    Z = np.load(f'{RUNS}/EOC_f{f}/feat/f_clite.npz')
    pk = lambda F: {np.packbits(r).tobytes() for r in F.astype(np.uint8)}
    fte = pk(Z['Fte'])
    return f, dict(n_train=ntr, n_val=nva, n_test30=nte, filename_overlap_trainval_test30=name_overlap,
                   pixel_overlap_tr_te=len(htr & hte), pixel_overlap_va_te=len(hva & hte),
                   n_unique_pix=[len(htr), len(hva), len(hte)],
                   featrow_overlap_Ftr_Fte=len(pk(Z['Ftr']) & fte), featrow_overlap_Fva_Fte=len(pk(Z['Fva']) & fte))
if __name__ == '__main__':
    with Pool(4) as P:
        for f, r in P.map(work, range(8)): print(f, r)
