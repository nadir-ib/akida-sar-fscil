"""V8-C self-tests (host, no image opened, no test score). Writes docs/paper/evidence/v8c/dry/selftest.json.
T1  v8c_common.draw15 with the V7 class-draw seed [2027, 7] reproduces the V7 manifests' band, guard, val, train, pool and
    pool_az for all 40 types (proves that the reuse of the frozen vc.draw_class with placeholder test lists leaves the
    15-degree draws unchanged).
T2  wfrontier with unit weights equals v7_posthoc.exact_frontier exactly (beta, base, new) on random tie-rich matrices;
    with type weights on equal class counts it equals the unweighted frontier.
T2b with UNEQUAL type counts (3-59 rows per type), every frontier point equals a brute-force beta shift of the new-class
    columns followed by the weighted tie-credit default point; the weighted default equals the mean of per-type accuracies.
T3  wdefault equals the frontier point at beta = 0 (weighted).
T4  configuration: seeds differ from V7 (partition, class draw, fold seeds, fine-tune seeds); F_sep status reported.
Run: python exp/v8c/v8c_selftest.py"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v8c_common as v8
vc = v8.apply()
import v7_posthoc as vp
import v7_aggregate as va
from v8c_analysis import wfrontier, wdefault


def t1():
    m = json.load(open(f'{v8.V7_MANIFESTS}/JOINT.json')); f0 = json.load(open(f'{v8.V7_MANIFESTS}/EOC_f0.json'))
    types = v8.types40(); bad = []
    for i, cl in enumerate(types):
        d = v8.draw15(i, vc.list_tifs(vc.DATA_ROOT, 'train', cl), seed_pair=[2027, 7])
        j = m['classes'][cl]
        for k in ('band_az', 'guard_az', 'train', 'val'):
            if d[k] != j[k]:
                bad.append((cl, k))
        e = next(mm['classes'][cl] for mm in [json.load(open(f'{v8.V7_MANIFESTS}/EOC_f{f}.json')) for f in range(8)]
                 if mm['classes'][cl]['role'] == 'new')
        if d['pool'] != e['pool'] or d['pool_az'] != e['pool_az']:
            bad.append((cl, 'pool'))
    d8 = v8.draw15(0, vc.list_tifs(vc.DATA_ROOT, 'train', types[0]))
    return dict(n_types=len(types), mismatches=bad, PASS=not bad,
                v8c_draw_differs_from_v7=d8['train'] != m['classes'][types[0]]['train'])


def t2():
    rng = np.random.default_rng(5); out = []
    for trial in range(20):
        n = 400; y = rng.integers(0, 40, n); y[:5] = np.arange(35, 40); y[5:10] = np.arange(5)
        S = rng.integers(0, 6, (n, 40)).astype(np.float32)           # small integers: many exact ties
        b1, B1, N1, _ = vp.exact_frontier(S, y); b2, B2, N2 = wfrontier(S, y, np.ones(n))
        out.append(bool(np.array_equal(b1, b2) and np.allclose(B1, B2, atol=1e-12) and np.allclose(N1, N2, atol=1e-12)))
    y = np.repeat(np.arange(40), 7); S = rng.normal(size=(len(y), 40))
    _, B1, N1, _ = vp.exact_frontier(S, y); _, B2, N2 = wfrontier(S, y, v8.type_weights(y))
    eq_counts = bool(np.allclose(B1, B2) and np.allclose(N1, N2))
    return dict(unit_weight_trials_equal=sum(out), n_trials=len(out), equal_counts_typeweight_equal=eq_counts, PASS=all(out) and eq_counts)


def t2b():
    rng = np.random.default_rng(7); devs, means = [], []
    for trial in range(15):
        cnt = rng.integers(3, 60, 40); y = np.repeat(np.arange(40), cnt); n = len(y)
        S = rng.integers(0, 6, (n, 40)).astype(np.float64); w = v8.type_weights(y)
        beta, B, N = wfrontier(S, y, w)
        for i in np.unique(np.linspace(0, len(beta) - 1, 15).astype(int)):
            S2 = S.copy(); S2[:, 35:] += beta[i]; b, nn = wdefault(S2, y, w); devs.append(max(abs(b - B[i]), abs(nn - N[i])))
        b0, n0 = wdefault(S, y, w)
        cr = va.tie_credit(S, y); pc = np.array([cr[y == c].mean() for c in range(40)])
        means.append(max(abs(b0 - 100 * pc[:35].mean()), abs(n0 - 100 * pc[35:].mean())))
    return dict(n_points=len(devs), max_dev_bruteforce=float(max(devs)), max_dev_type_mean=float(max(means)),
                PASS=bool(max(devs) < 1e-9 and max(means) < 1e-9))


def t3():
    rng = np.random.default_rng(6); y = rng.integers(0, 40, 600); y[:40] = np.arange(40)
    S = rng.integers(0, 5, (600, 40)).astype(np.float32); w = v8.type_weights(y)
    beta, B, N = wfrontier(S, y, w); b0, n0 = wdefault(S, y, w)
    j = min(int(np.searchsorted(beta, 0.0)), len(beta) - 1); k = j if (beta[j] == 0.0 and j % 2 == 1) else (j if j % 2 == 0 else j - 1)
    return dict(dev=float(max(abs(B[k] - b0), abs(N[k] - n0))), PASS=bool(max(abs(B[k] - b0), abs(N[k] - n0)) < 1e-9))


def t4():
    c = v8.cfg()
    G8, G7 = v8.groups8(), vc.groups()
    return dict(partition_differs=G8 != G7, class_draw=c['seeds']['class_draw'], seed_base=c['seeds']['seed_base'],
                fold_seed_0=vc.fold_seed(0), ft_seeds=[v8.ft_seed(f, k) for f in range(8) for k in range(2)],
                F_sep_status=c['F_sep']['status'],
                PASS=G8 != G7 and c['seeds']['class_draw'] != [2027, 7] and vc.fold_seed(0) == 20280)


def main():
    res = dict(T1=t1(), T2=t2(), T2b=t2b(), T3=t3(), T4=t4())
    res['PASS'] = all(v['PASS'] for v in res.values() if isinstance(v, dict))
    out = f'{v8.EVID8}/dry/selftest.json'; os.makedirs(os.path.dirname(out), exist_ok=True)
    vc.atomic_json(out, res)
    print(json.dumps({k: (v['PASS'] if isinstance(v, dict) else v) for k, v in res.items()}))
    return 0 if res['PASS'] else 1


if __name__ == '__main__':
    sys.exit(main())
