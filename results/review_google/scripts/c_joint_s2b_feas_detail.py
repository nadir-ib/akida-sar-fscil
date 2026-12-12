"""S2b feasibility detail (post hoc): per type, exact max number of restricted-pool azimuths pairwise >= 10 deg apart
(brute-force max independent set on the 5-deg circular grid), greedy failure rate of the acq rule over 2000 random
permutations, and which (fold, rep) of reps 0-9 fail under the seeded rule. Train-only restriction (1,513 files)."""
import sys, json, itertools
import numpy as np
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/docs/paper/evidence/review_google/scripts')
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/exp')
import v7_common as vc
from c_joint_s2b_restricted import restricted_rows, K, NN, EV

def mis(azs):
    azs = sorted(azs); best = 0
    # exact: backtracking
    def rec(i, chosen):
        nonlocal best
        if len(chosen) + (len(azs) - i) <= best: return
        if i == len(azs): best = max(best, len(chosen)); return
        a = azs[i]
        if all(vc.circ(a, b) >= 10 for b in chosen): rec(i + 1, chosen + [a])
        rec(i + 1, chosen)
    rec(0, []); return best

rng = np.random.default_rng(0); rows = []; fold_fail = {}
for f in range(8):
    keep, kept, new = restricted_rows(f); seed = vc.fold_seed(f)
    ynp = np.array([kept[i][2] for i in keep]); paz = np.array([kept[i][3] for i in keep])
    for c in range(NN):
        azs = sorted(set(paz[ynp == c].tolist())); fails = 0
        for _ in range(2000):
            acc = []
            for a in np.array(azs)[rng.permutation(len(azs))]:
                if all(vc.circ(a, b) >= 10 for b in acc): acc.append(int(a))
                if len(acc) == K: break
            fails += len(acc) < K
        rows.append(dict(fold=f, type=new[c], n_files=int((ynp == c).sum()), n_distinct_az=len(azs), max_spaced_az=mis(azs),
                         greedy_fail_rate=fails / 2000, azimuths=azs))
    ff = []
    for rep in range(10):
        try: vc.shots(ynp, paz, seed, rep, K, 'acq')
        except RuntimeError as e: ff.append((rep, str(e)))
    fold_fail[f] = ff
out = dict(label='POST HOC S2b feasibility detail, train-only restriction', per_type=rows,
           n_types_exactly_feasible=sum(r['max_spaced_az'] >= K for r in rows),
           n_types_greedy_never_fails=sum(r['greedy_fail_rate'] == 0 for r in rows),
           seeded_rule_failures_reps0_9={str(k): v for k, v in fold_fail.items()})
json.dump(out, open(f'{EV}/C_joint_s2b_feasibility_detail.json', 'w'), indent=1)
for r in rows:
    if r['greedy_fail_rate'] > 0 or r['max_spaced_az'] < K: print({k: v for k, v in r.items()})
print('exact feasible', out['n_types_exactly_feasible'], 'greedy never fails', out['n_types_greedy_never_fails'])
print({k: len(v) for k, v in fold_fail.items()})
