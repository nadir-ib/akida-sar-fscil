"""VERIFIER: P2-7 sensitivity. (a) b at the other end of the tied pseudo-HA maximum and the full-partition b;
(b) per-fold calibrated/oracle offset ratio per learner; (c) decomposition of the HA contrast into oracle part and
transfer loss. Reads vp27_result.json and the saved test scores."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vp27_offsets_test import point, hm, nb_ci, RUNS, NBT
D = os.path.dirname(os.path.abspath(__file__)); V = json.load(open(f'{D}/vp27_result.json'))
alt = {}
for f in range(8):
    y = np.load(f'{RUNS}/EOC_f{f}/feat/f_clite.npz')['yte']
    zc = np.load(f'{RUNS}/EOC_f{f}/arms/F_scores.npz'); zh = np.load(f'{RUNS}/EOC_f{f}/host/host_aug_scores.npz')
    c = V['calib'][str(f)]
    for nm, z, pre, cl in (('chip', zc, '', 'rule'), ('ncm', zh, 'ncm__', 'ncm')):
        for var, b in (('tiedmax', c[cl]['tied_range'][1]), ('fullpart', c[cl]['full_partition_b'])):
            alt.setdefault((nm, var), []).append(np.mean([hm(*point(z[f'{pre}r{r}_K5_acq'], y, b, NBT)[:2]) for r in range(30)]))
print('chip-ncm HA, b = top of tied range:', nb_ci(np.array(alt[('chip', 'tiedmax')]) - np.array(alt[('ncm', 'tiedmax')])))
print('chip-ncm HA, b from full partition:', nb_ci(np.array(alt[('chip', 'fullpart')]) - np.array(alt[('ncm', 'fullpart')])))
for nm, cl in (('chip', 'rule'), ('F_sw', 'rule'), ('ncm', 'ncm'), ('ncm_cont', 'ncm_cont')):
    rat = [V['calib'][str(f)][cl]['b'] / V['levels'][str(f)][nm]['oracle_b'] for f in range(8)]
    gap = [V['levels'][str(f)][nm]['maxHA'] - V['levels'][str(f)][nm]['HA'] for f in range(8)]
    rec = [(V['levels'][str(f)][nm]['HA'] - V['levels'][str(f)][nm]['HA0']) / (V['levels'][str(f)][nm]['maxHA'] - V['levels'][str(f)][nm]['HA0']) for f in range(8)]
    print(nm, 'b_cal/b_oracle per fold', np.round(rat, 2), 'mean', round(np.mean(rat), 3), '| gap mean', round(np.mean(gap), 3),
          '| share of b=0->oracle HA recovered', round(np.mean(rec), 3))
L = V['levels']
print('oracle contrast chip-ncm maxHA', nb_ci([L[str(f)]['chip']['maxHA'] - L[str(f)]['ncm']['maxHA'] for f in range(8)]))
print('transfer-loss contrast (gap_chip - gap_ncm)', nb_ci([(L[str(f)]['chip']['maxHA'] - L[str(f)]['chip']['HA']) - (L[str(f)]['ncm']['maxHA'] - L[str(f)]['ncm']['HA']) for f in range(8)]))
print('q (expected share of test rows sent to new group; true share 0.125) chip/ncm cal:', round(np.mean([L[str(f)]['chip']['q'] for f in range(8)]), 3), round(np.mean([L[str(f)]['ncm']['q'] for f in range(8)]), 3))
print('pseudo q at chosen b (true share 5/35 = 0.143) rule/ncm:', round(np.mean([V['calib'][str(f)]['rule']['pseudo_q'] for f in range(8)]), 3), round(np.mean([V['calib'][str(f)]['ncm']['pseudo_q'] for f in range(8)]), 3))
