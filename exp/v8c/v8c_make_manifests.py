"""V8-C manifests (ADDENDUM_V8C.md section 3). Names and 15-degree training XML only; never opens a .tif.
Real:  python exp/v8c/v8c_make_manifests.py [--out runs_v8c/manifests]
       -> EOC_f{f}.json (f = 0..7), MANIFESTS.meta.json and a names-only feasibility summary manifest_check.json:
          partition and its overlap with the V7 groups, per-type test counts, the exposure assertions (no chosen test name
          in any V7 manifest, every chosen name in the relaxed tier and not flagged near-duplicate, all on disk under
          test_30/<type>/), and acquisition-distinct shot feasibility for every (fold, repeat, K) of the run (names only).
Dry:   python exp/v8c/v8c_make_manifests.py --dry --out DIR
       -> tiny manifests whose 'test30' role holds 15-degree TRAIN images that are in no other role of that class
          (pseudo-test; flagged dry); no 30-degree name, no candidate list and no V7 test list is read.
The manifests are byte-identical on re-run."""
import os, sys, json, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v8c_common as v8
import v7_common as vc
import v7_make_manifests as vm          # class_xml (15-degree XML; asserts one target_id per type)
from v7_data import files_sha

C = vc.C


def fold_manifest(f, G, D, X, T, root, dry=False):
    base, new = vc.fold_roles(f, G)
    cl = {}
    for i, c in enumerate(base + new):
        d = D[c]; role = 'base' if i < C['N_BASE'] else 'new'
        e = dict(id=i, idx=d['idx'], role=role, target_id=X[c]['target_id'], subclass=X[c]['subclass'],
                 xml_class=X[c]['xml_class'], n_distinct_az=d['n_distinct_az'], band_az=d['band_az'], guard_az=d['guard_az'])
        if role == 'base':
            e.update(train=d['train'], val=d['val'])
        else:
            e.update(pool=d['pool'], pool_az=d['pool_az'])
        e.update(test30=T[c])
        cl[c] = e
    seeds = {str(k): v8.ft_seed(f, k) for k in range(v8.cfg()['backbones_per_fold'])}
    return dict(protocol='ADDENDUM_V8C', dry=bool(dry), kind='fold', family='EOC', fold=f, seed=vc.fold_seed(f), root=root,
                groups=G, base_types=base, new_types=new, ft_seeds=seeds, classes=cl, files_sha=files_sha(cl))


def validate8(m, dry=False):
    """Name-level asserts (V7 validate, adapted: test30 count per type is min(n, cap); there is no test45 role)."""
    cl = m['classes']; assert files_sha(cl) == m['files_sha']
    assert sorted(e['id'] for e in cl.values()) == list(range(C['N_TYPES']))
    base, new = m['base_types'], m['new_types']
    assert len(base) == C['N_BASE'] and len(new) == C['N_NEW'] and base == sorted(base) and new == m['groups'][m['fold']]
    seen = {}
    for c, e in cl.items():
        roles = (['train', 'val'] if e['role'] == 'base' else ['pool']) + ['test30']
        assert [r for r in ('train', 'val', 'pool', 'test30', 'test45') if r in e] == roles, (c, roles)
        for r in roles:
            L = e[r]; assert len(set(L)) == len(L) and L, (c, r)
            dep = 15 if (r != 'test30' or dry) else 30
            assert all(vc.parse_name(n)[2] == dep for n in L), (c, r, 'depression')
            for n in L:
                assert n not in seen, f'{n} in two roles: {seen[n]} and {(c, r)}'
                seen[n] = (c, r)
        if not dry:
            want = dict(train=C['N_TRAIN'], val=C['N_VAL'], pool=C['N_POOL'])
            for r in roles[:-1]:
                assert len(e[r]) == want[r], (c, r, len(e[r]))
            assert len(e['test30']) <= v8.cfg()['test_pool']['cap_per_type']
        if e['role'] == 'base':
            tr_az = {vc.parse_name(n)[3] for n in e['train']}
            assert not tr_az & (set(e['band_az']) | set(e['guard_az']))
            assert {vc.parse_name(n)[3] for n in e['val']} <= set(e['band_az'])
        else:
            assert e['pool_az'] == [vc.parse_name(n)[3] for n in e['pool']]
    return True


def shot_feasibility(m, R, Ks=(5, 10)):
    """D-13 acquisition-distinct shots (vc.shots_acq) succeed for every repeat and K (names only). Returns failures."""
    new = m['new_types']; az = []; y = []
    for j, c in enumerate(new):
        az += m['classes'][c]['pool_az']; y += [j] * len(m['classes'][c]['pool_az'])
    y = np.array(y); fails = []
    for K in Ks:
        for r in range(R):
            try:
                vc.shots_acq(y, az, m['seed'], r, K)
            except RuntimeError as e:
                fails.append(dict(rep=r, K=K, err=str(e)))
    return fails


def build(root, out, dry=False):
    t0 = time.time(); root = os.path.abspath(root); c = v8.cfg()
    G = v8.groups8(root); types = v8.types40(root)
    G7 = vc.groups(root)
    D = {cl: v8.draw15(i, vc.list_tifs(root, 'train', cl)) for i, cl in enumerate(types)}
    X = {cl: vm.class_xml(root, cl, D[cl]) for cl in types}
    T, check = {}, {}
    if dry:
        dc = c['dry']; rng = np.random.default_rng([2028, 99])
        for cl in types:                                   # tiny subsets of the real draws + pseudo-test from unused 15-deg files
            d = D[cl]
            d['train'] = sorted(rng.choice(d['train'], dc['n_train'], replace=False).tolist())
            d['val'] = sorted(rng.choice(d['val'], dc['n_val'], replace=False).tolist())
            keep = sorted(rng.choice(len(d['pool']), dc['n_pool'], replace=False).tolist())
            d['pool'] = [d['pool'][i] for i in keep]; d['pool_az'] = [d['pool_az'][i] for i in keep]
            used = set(d['train']) | set(d['val']) | set(d['pool'])
            free = [n for n in vc.list_tifs(root, 'train', cl) if n not in used and
                    vc.parse_name(n)[3] not in set(d['band_az']) | set(d['guard_az'])]
            T[cl] = sorted(rng.choice(free, dc['n_test'], replace=False).tolist())
    else:
        cand = json.load(open(v8.CAND)); v7t = v8.v7_test_names()
        for i, cl in enumerate(types):
            el = v8.eligible_test(cl, cand)
            T[cl] = v8.draw_test(i, el)
            on_disk = set(vc.list_tifs(root, 'test_30', cl))
            assert set(T[cl]) <= on_disk, (cl, 'chosen test name not under test_30/<type>')
            assert not set(T[cl]) & v7t, (cl, 'chosen test name appears in a V7 manifest')
            check[cl] = dict(eligible=len(el), chosen=len(T[cl]))
    folds = []
    for f in range(8):
        m = fold_manifest(f, G, D, X, T, root, dry); validate8(m, dry); folds.append(m)
    for cl in types:                                       # draws identical across folds; each type new exactly once
        roles = [m['classes'][cl]['role'] for m in folds]; assert roles.count('new') == 1
        for r in ('train', 'val', 'pool', 'test30'):
            vals = [m['classes'][cl][r] for m in folds if r in m['classes'][cl]]
            assert all(v == vals[0] for v in vals), (cl, r)
    os.makedirs(out, exist_ok=True)
    for m in folds:
        vc.atomic_json(f'{out}/EOC_f{m["fold"]}.json', m)
    summary = dict(dry=dry, partition_seed=c['seeds']['partition'], groups=G, v7_groups=G7,
                   max_shared_with_any_v7_group=[max(len(set(g) & set(h)) for h in G7) for g in G],
                   pairs_co_grouped_in_v7=sum(1 for g in G for i, a in enumerate(g) for b in g[i + 1:]
                                              if any(a in h and b in h for h in G7)),
                   seed_base=c['seeds']['seed_base'], ft_seeds={m['fold']: m['ft_seeds'] for m in folds},
                   class_draw_seed=c['seeds']['class_draw'])
    if not dry:
        n = np.array([check[cl]['chosen'] for cl in types], float)
        summary.update(test_counts=check, n_test_total=int(n.sum()), n_test_min=int(n.min()),
                       n_test_harmonic=float(len(n) / np.sum(1 / n)),
                       new_test_per_fold={m['fold']: [len(T[cl]) for cl in m['new_types']] for m in folds},
                       exposure_asserts='every chosen name: relaxed tier, not near_dup, on disk under test_30/<type>, in no V7 manifest')
    R = c['dry']['repeats'] if dry else c['repeats']
    summary['shot_failures'] = {m['fold']: shot_feasibility(m, R) for m in folds}
    summary['shot_feasible_all'] = not any(summary['shot_failures'].values())
    summary['sha256'] = {f'EOC_f{m["fold"]}': vc.sha256_file(f'{out}/EOC_f{m["fold"]}.json') for m in folds}
    summary['wall_s'] = round(time.time() - t0, 1)
    vc.atomic_json(f'{out}/manifest_check.json', summary)
    return folds, summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=vc.DATA_ROOT); ap.add_argument('--out', default=f'{v8.RUNS8}/manifests')
    ap.add_argument('--dry', action='store_true')
    A = ap.parse_args(argv)
    v8.apply()
    if not A.dry and os.path.abspath(A.out).startswith(os.path.abspath(v8.RUNS8)) and os.path.exists(v8.FREEZE8):
        raise SystemExit('refusing: manifests are built before the freeze and then only verified')
    folds, s = build(A.root, os.path.abspath(A.out), A.dry)
    print(f'manifests written to {A.out}; shots feasible: {s["shot_feasible_all"]}'
          + ('' if A.dry else f'; test images {s["n_test_total"]} (min {s["n_test_min"]}, harmonic {s["n_test_harmonic"]:.1f})'), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
