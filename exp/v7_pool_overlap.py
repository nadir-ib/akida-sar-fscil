"""V7 pool overlap (c1 PLAN §4.12; protocol draft §12 'pool reuse', item 10). From exp/v6_pool_overlap.py. Names only.
V7 files by role (base train, base val, new pool, test_30, test_45; union over the 8 fold manifests) against
V4 (runs_atrnet/ATR_EOC_s1..s5 manifests), V5 (new-class pools re-derived from names with the novel_data rng) and V6
(runs_v6/atr/EOC_f*/manifest.json), and the SOC runs V4_SOC (runs_atrnet/ATR_SOC_s1..s5) and V6_SOC (runs_v6/atr/SOC_f*):
SOC_40classes mixes all depressions and shares file names with EOC test_30/test_45 (names and sizes, 8 Oct).
Also lists every manifest under runs*/ (other than the V7 manifests) that names a test_45 file, split into EOC and other families.
File id = (class, file name). Output: docs/paper/evidence/v7_prereg/v7_pool_overlap.json (default).
Run: python exp/v7_pool_overlap.py [--manifest-dir D] [--out F]"""
import os, sys, json, argparse, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_common as vc

R = vc.REPO; ROOT = vc.DATA_ROOT
ROLES = ('train', 'val', 'pool', 'test30', 'test45')


def v7_sets(mdir):
    S = {r: set() for r in ROLES}; sizes = {r: 0 for r in ROLES}
    for f in range(vc.C['N_FOLDS']):
        m = json.load(open(f'{mdir}/EOC_f{f}.json'))
        for c, e in m['classes'].items():
            for r in ROLES:
                if r in e:
                    S[r] |= {(c, x) for x in e[r]}; sizes[r] += len(e[r])
    return S, sizes


def prior_sets():
    v6_tr, v6_te = set(), set()
    for f in range(8):
        m = json.load(open(f'{R}/runs_v6/atr/EOC_f{f}/manifest.json'))
        for c, u in m['files'].items():
            for role in ('train', 'val', 'pool'):
                v6_tr |= {(c, x) for x in u.get(role, [])}
            v6_te |= {(c, x) for x in u['test']}
    v4_tr, v4_te = set(), set()
    for s in range(1, 6):
        m = json.load(open(f'{R}/runs_atrnet/ATR_EOC_s{s}/manifest.json'))
        v4_tr |= {(c, x) for c, u in m['files'].items() for x in u['train'] + u['val']}
        v4_te |= {(c, x) for c, u in m['files'].items() for x in u['test']}
    soc = set(os.listdir(f'{ROOT}/SOC_40classes/train')) & set(os.listdir(f'{ROOT}/SOC_40classes/test'))
    eoc = set(os.listdir(f'{ROOT}/{vc.EOC}/train')) & set(os.listdir(f'{ROOT}/{vc.EOC}/test_30'))
    cls = sorted(soc & eoc); perm = np.random.default_rng(2026).permutation(len(cls)); cls = [cls[i] for i in perm]
    v5_tr, v5_te = set(), set()
    for s in range(1, 6):                                      # exact rng of exp/novel_data.py (see v6_pool_overlap.py)
        known = json.load(open(f'{R}/runs_atrnet/ATR_EOC_s{s}/manifest.json'))['config']['known']
        assert cls[s * 5:(s + 1) * 5] == known
        UN = cls[30:35] if s % 2 == 1 else cls[35:40]; rng = np.random.default_rng([0, 5005, s, 0])
        for c in UN:
            ft = vc.list_tifs(ROOT, 'train', c); fe = vc.list_tifs(ROOT, 'test_30', c)
            v5_tr |= {(c, ft[j]) for j in rng.choice(len(ft), min(200, len(ft)), replace=False)}
            v5_te |= {(c, fe[j]) for j in rng.choice(len(fe), min(400, len(fe)), replace=False)}
    soc = {}
    for tag, paths in (('V4_SOC', [f'{R}/runs_atrnet/ATR_SOC_s{s}/manifest.json' for s in range(1, 6)]),
                       ('V6_SOC', [f'{R}/runs_v6/atr/SOC_f{f}/manifest.json' for f in range(8)])):
        tr, te = set(), set()
        for p in paths:
            for c, u in json.load(open(p))['files'].items():
                for role in ('train', 'val', 'pool'):
                    tr |= {(c, x) for x in u.get(role, [])}
                te |= {(c, x) for x in u['test']}
        soc[tag] = (tr, te)
    return dict(V4=(v4_tr, v4_te), V5=(v5_tr, v5_te), V6=(v6_tr, v6_te), **soc)


def tif_names(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from tif_names(v)
    elif isinstance(o, list):
        for v in o:
            yield from tif_names(v)
    elif isinstance(o, str) and o.endswith('.tif'):
        yield o


def test45_in_other_manifests(mdir):
    t45 = {f for c in os.listdir(f'{ROOT}/{vc.EOC}/test_45') for f in vc.list_tifs(ROOT, 'test_45', c)}
    hits, n = {}, 0
    mine = {os.path.abspath(p) for p in glob.glob(f'{mdir}/*.json')}
    for p in sorted(glob.glob(f'{R}/runs*/**/manifest*.json', recursive=True) + glob.glob(f'{R}/runs*/**/manifests/*.json', recursive=True)):
        if os.path.abspath(p) in mine or os.path.abspath(p).startswith(vc.RUNS + os.sep):     # V7's own manifests list test_45 by design
            continue
        n += 1
        try:
            names = set(tif_names(json.load(open(p))))
        except Exception:
            continue
        h = sorted(x for x in names if x in t45 or (vc.NAME_RE.match(os.path.basename(x)) and vc.parse_name(x)[2] == 45))
        if h:
            hits[os.path.relpath(p, R)] = len(h)
    eoc = {k: v for k, v in hits.items() if 'EOC' in k}
    return dict(n_manifests_checked=n, manifests_listing_test45=hits, eoc_manifests_listing_test45=eoc,
                ok_eoc=not eoc, ok_all=not hits)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest-dir', default=f'{vc.RUNS}/manifests'); ap.add_argument('--out', default=f'{vc.PREREG}/v7_pool_overlap.json')
    A = ap.parse_args(argv); t0 = time.time()
    S, sizes = v7_sets(A.manifest_dir); P = prior_sets()
    out = dict(v7_unique={r: len(S[r]) for r in ROLES}, v7_listed={r: sizes[r] for r in ROLES}, by_role={})
    for r in ROLES:
        out['by_role'][r] = {v: dict(in_trainside=len(S[r] & P[v][0]), in_test=len(S[r] & P[v][1]),
                                     in_any=len(S[r] & (P[v][0] | P[v][1])), new=len(S[r] - P[v][0] - P[v][1])) for v in P}
        U = set().union(*[P[v][0] | P[v][1] for v in P])
        out['by_role'][r]['any_prior'] = dict(in_any=len(S[r] & U), new=len(S[r] - U))
    out['test45_fresh'] = test45_in_other_manifests(A.manifest_dir)
    out['notes'] = ('file id = (class, file name); V7 sets are unions over the 8 fold manifests (test lists are identical across '
                    'folds); trainside = base train+val and new pool; V5 pools re-derived from names with the novel_data rng.')
    vc.atomic_json(A.out, out); vc.write_meta(A.out, __file__, sys.argv if argv is None else argv, time.time() - t0)
    print(f'pool overlap written: {A.out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
