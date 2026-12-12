"""Brute-force check of the verifier's frontier on REAL score matrices (random vertices), plus H6 at r0 by direct offset
search. Run: python -I brute_real.py <repo_root>"""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recompute import frontier, default_point, NB
R = sys.argv[1]; rng = np.random.default_rng(7); nchk = 0; worst = 0.0
for bb, src, key in (('EOC_f2_s1', 'arms/F_scores.npz', 'r0_K5_acq'), ('EOC_f2_s1', 'host/host_aug_scores.npz', 'ncm__r0_K5_acq'),
                     ('EOC_f5_s0', 'arms/F_sw_scores.npz', 'r7_K5_acq'), ('EOC_f5_s0', 'host/host_aug_scores.npz', 'binproto__r7_K5_acq')):
    y = np.load(f'{R}/runs_v8c/{bb}/feat/f_clite.npz')['yte'].astype(int); w = 1.0 / np.bincount(y, minlength=40)[y]
    S = np.load(f'{R}/runs_v8c/{bb}/{src}')[key].astype(np.float64); B, N = frontier(S, y, w)
    U = np.unique(S[:, :NB].max(1) - S[:, NB:].max(1))
    betas = np.concatenate([[U[0] - 1], np.ravel(np.column_stack([U, np.concatenate([(U[:-1] + U[1:]) / 2, [U[-1] + 1]])]))])
    for i in rng.choice(len(betas), 40, replace=False):
        S2 = S.copy(); S2[:, NB:] += betas[i]; b, n = default_point(S2, y, w)
        worst = max(worst, abs(b - B[i]), abs(n - N[i])); nchk += 1
    print(bb, key, 'unique thresholds', len(U), 'vertices', len(B), 'base range %.2f..%.2f' % (B.min(), B.max()))
print('real-matrix vertices brute-forced:', nchk, 'max |diff| points:', worst)
