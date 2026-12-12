"""V8-C post-run verifier: test-pool hygiene (names + pixel SHA-1). Independent; imports no project code. Read-only.
Run: python -I hygiene.py <repo_root>"""
import sys, json, glob, os
import numpy as np
R = sys.argv[1]
def J(p): return json.load(open(os.path.join(R, p)))

def v8_test_sets():
    out = {}
    for f in range(8):
        m = J(f'runs_v8c/manifests/EOC_f{f}.json')
        out[f] = {(t, n) for t, c in m['classes'].items() for n in c['test30']}
    return out

def v7_all_names():
    s = set(); nlists = 0
    for p in sorted(glob.glob(os.path.join(R, 'runs_v7/manifests/*.json'))):
        m = json.load(open(p))
        if 'classes' not in m: continue
        for t, c in m['classes'].items():
            for k, v in c.items():
                if isinstance(v, list) and v and isinstance(v[0], str):
                    s |= {(t, n) for n in v}; nlists += 1
    return s, nlists

def check(v8, v7, cand, sha):
    res = {}
    sets = list(v8.values()); res['identical_across_folds'] = all(x == sets[0] for x in sets)
    T = sets[0]; res['n_test'] = len(T)
    res['overlap_with_v7_names'] = len(T & v7)
    tier = {(t, e['name']): e for t, d in cand['per_type'].items() for e in d['test30_v7_unread']}
    res['not_in_tier'] = sum(1 for x in T if x not in tier)
    res['near_dup_chosen'] = sum(1 for x in T if x in tier and tier[x]['near_dup'])
    # pixel level: sha1 of V8-C test images vs sha1 of every image named in any V7 manifest
    key = {(c, n): h for c, n, h in zip(sha['cls'], sha['names'], sha['sha1_px'])}
    miss = [x for x in T if x not in key]; res['test_without_sha1'] = len(miss)
    v7h = {key[x] for x in v7 if x in key}; res['v7_names_with_sha1'] = len(v7h)
    th = [key[x] for x in T if x in key]
    res['pixel_overlap_with_v7'] = sum(1 for h in th if h in v7h)
    res['pixel_dups_within_test'] = len(th) - len(set(th))
    return res

if __name__ == '__main__':
    v8 = v8_test_sets(); v7, nl = v7_all_names()
    cand = J('docs/paper/evidence/v8c_prep/candidate_lists.json')
    sha = np.load(os.path.join(R, 'docs/paper/evidence/v8c_prep/universe_sha1.npz'))
    sha = {k: sha[k] for k in sha.files}
    print('V7 name lists read:', nl, 'V7 (type,name) pairs:', len(v7))
    r = check(v8, v7, cand, sha); print('REAL', json.dumps(r))
    # per-type counts vs manifest_check and vs yte of every backbone
    mc = J('runs_v8c/manifests/manifest_check.json')['test_counts']
    T = v8[0]; cnt = {}
    for t, n in T: cnt[t] = cnt.get(t, 0) + 1
    print('counts == manifest_check (chosen):', cnt == {k: v['chosen'] for k, v in mc.items()}, 'min', min(cnt.values()), 'max', max(cnt.values()),
          'shortest/longest type:', min(cnt, key=cnt.get), max(cnt, key=cnt.get))
    bad = []
    for f in range(8):
        m = J(f'runs_v8c/manifests/EOC_f{f}.json'); ids = {t: c['id'] for t, c in m['classes'].items()}
        exp = np.zeros(40, int)
        for t, c in m['classes'].items(): exp[c['id']] = len(c['test30'])
        for k in (0, 1):
            y = np.load(os.path.join(R, f'runs_v8c/EOC_f{f}_s{k}/feat/f_clite.npz'))['yte']
            got = np.bincount(y, minlength=40)
            newids = sorted(c['id'] for t, c in m['classes'].items() if c['role'] == 'new')
            if not (np.array_equal(got, exp) and newids == [35, 36, 37, 38, 39]): bad.append((f, k))
    print('yte counts == manifest for 16 backbones; bad:', bad)
    # R-17 fault injection: plant one V7 name and one near-dup in a copy; both must be caught
    v8i = {f: set(s) for f, s in v8.items()}; planted = sorted(v7)[0]
    for f in v8i: v8i[f].add(planted)
    nd = next(x for x, e in ((((t, e['name']), e)) for t, d in cand['per_type'].items() for e in d['test30_v7_unread']) if e['near_dup'])
    for f in v8i: v8i[f].add(nd)
    v8i[3].add(('X', 'y.tif'))
    print('INJECTED', json.dumps(check(v8i, v7, cand, sha)))
