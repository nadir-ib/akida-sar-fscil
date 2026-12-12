"""V7 manifests (c1 PLAN §4.2, R13, D-1..D-8, D-13a; FINAL_PLAN A11.1/A18). Runs BEFORE the freeze.
Inputs: file NAMES of EOC train / test_30 / test_45 and the 15-degree training XML of the drawn train/val/pool files.
Never opens a .tif or a test XML. Draws come only from v7_common.draw_class (fixed per class, independent of fold).
Outputs (byte-identical on re-run): <out>/EOC_f{f}.json, f = 0..7, and <out>/JOINT.json (base-role draws of all 40 types).
Class ids follow V7_SCHEMA: base = 35 types in sorted order (0..34), new = G_f in group order (35..39); JOINT: sorted 0..39.
--pixel-dups [--dups-out F] (AUDIT_A m2; PRE-freeze, opens 15-degree TRAIN images only): pixel-hash check over the drawn
train/val/pool files of all 40 types -> docs/paper/evidence/v7_prereg/pixel_dups_15deg.json; exit 1 if two different files
have identical pixels. (Test images are checked post-freeze by atrnet_pipeline_v7.py, A11.3.)
Run: python exp/v7_make_manifests.py [--root R] [--out DIR] | --pixel-dups [--root R] [--dups-out F]"""
import os, sys, json, argparse, time, itertools
import xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_common as vc
from v7_data import files_sha

C = vc.C
V6_RUNS = f'{vc.REPO}/runs_v6/atr'
ROLES15 = ('train', 'val', 'pool')
COUNTS = dict(train=C['N_TRAIN'], val=C['N_VAL'], pool=C['N_POOL'], test30=C['N_TEST30'], test45=C['N_TEST45'])
DEP = dict(train=15, val=15, pool=15, test30=30, test45=45)


def xml_info(root, cls, name):
    """Parse the 15-degree training XML of one drawn file; refuses anything but a 15-degree train name."""
    b, p, dep, az, _ = vc.parse_name(name)
    assert dep == 15, f'XML of a non-15-degree file requested: {name}'
    path = f'{root}/{vc.EOC}/train/{cls}/{name[:-4]}.xml'
    o = ET.parse(path).getroot()
    deg = lambda s: int(str(s).replace('°', '').strip())
    assert o.findtext('filename') == name, (path, o.findtext('filename'))
    assert o.findtext('object/type') == cls, (path, o.findtext('object/type'))
    assert deg(o.findtext('sensor/depression_angle')) == 15, path
    assert deg(o.findtext('sensor/target_azimuth_angle')) == az, path
    assert o.findtext('sensor/band').upper() == b and o.findtext('sensor/polarization').upper() == p, path
    return o.findtext('object/target_id'), o.findtext('object/subclass'), o.findtext('object/class')


def class_xml(root, cls, d):
    """A11.1: one target_id (one physical vehicle), one subclass and one class per type, from the drawn 15-degree files."""
    names = sorted(set(d['train']) | set(d['val']) | set(d['pool']))
    info = {xml_info(root, cls, n) for n in names}
    tid, sub, kls = (sorted({i[k] for i in info}) for k in range(3))
    assert len(tid) == 1, f'{cls}: target_ids {tid}'
    assert len(sub) == 1 and sub[0], f'{cls}: subclasses {sub}'
    assert len(kls) == 1 and kls[0], f'{cls}: classes {kls}'
    return dict(target_id=tid[0], subclass=sub[0], xml_class=kls[0], n_xml=len(names))


def draws(root, types):
    return {c: vc.draw_class(i, vc.list_tifs(root, 'train', c), vc.list_tifs(root, 'test_30', c),
                             vc.list_tifs(root, 'test_45', c)) for i, c in enumerate(types)}


def entry(d, x, cid, role, joint=False):
    e = dict(id=cid, idx=d['idx'], role=role, target_id=x['target_id'], subclass=x['subclass'], xml_class=x['xml_class'],
             n_distinct_az=d['n_distinct_az'], band_az=d['band_az'], guard_az=d['guard_az'])
    if role == 'base':
        e.update(train=d['train'], val=d['val'])
    else:
        e.update(pool=d['pool'], pool_az=d['pool_az'])
    e.update(test30=d['test30'])
    if not joint:
        e.update(test45=d['test45'])
    return e


def fold_manifest(f, G, D, X, root):
    base, new = vc.fold_roles(f, G)
    cl = {c: entry(D[c], X[c], i, 'base' if i < C['N_BASE'] else 'new') for i, c in enumerate(base + new)}
    return dict(protocol='FROZEN_PROTOCOL_V7', kind='fold', family='EOC', fold=f, seed=vc.fold_seed(f), root=root,
                groups=G, base_types=base, new_types=new, classes=cl, files_sha=files_sha(cl))


def joint_manifest(G, D, X, root):
    types = sorted(sum(G, []))
    cl = {c: entry(D[c], X[c], i, 'base', joint=True) for i, c in enumerate(types)}
    slices = {str(f): dict(new_types=G[f], new_ids=[types.index(c) for c in G[f]]) for f in range(C['N_FOLDS'])}
    return dict(protocol='FROZEN_PROTOCOL_V7', kind='joint', family='EOC', root=root, groups=G, types=types,
                fold_slices=slices, classes=cl, files_sha=files_sha(cl))


def validate(m, root=None):
    """Every c1 §4.2 assert that needs names only. With `root`, the band/guard rule is also re-derived from the listing."""
    cl = m['classes']
    assert files_sha(cl) == m['files_sha'], 'files_sha mismatch'
    ids = sorted(e['id'] for e in cl.values()); assert ids == list(range(len(cl))), ids
    if m['kind'] == 'fold':
        base, new = m['base_types'], m['new_types']
        assert len(base) == C['N_BASE'] and len(new) == C['N_NEW'] and not set(base) & set(new)
        assert base == sorted(base) and new == m['groups'][m['fold']]
        assert [cl[c]['id'] for c in base + new] == list(range(C['N_TYPES']))
        assert all(cl[c]['role'] == 'base' for c in base) and all(cl[c]['role'] == 'new' for c in new)
    else:
        assert len(cl) == C['N_TYPES'] and list(cl) == m['types'] and all(e['role'] == 'base' for e in cl.values())
        parts = sorted(i for s in m['fold_slices'].values() for i in s['new_ids'])
        assert parts == list(range(C['N_TYPES'])), 'JOINT slices do not partition the 40 classes'
    seen_names = {}
    for c, e in cl.items():
        roles = [r for r in ('train', 'val', 'pool', 'test30', 'test45') if r in e]
        assert roles == (['train', 'val'] if e['role'] == 'base' else ['pool']) + ['test30'] + (['test45'] if m['kind'] == 'fold' else [])
        for r in roles:
            L = e[r]
            assert len(L) == COUNTS[r] and len(set(L)) == len(L), (c, r, len(L))
            assert all(vc.parse_name(n)[2] == DEP[r] for n in L), (c, r, 'depression')
            for n in L:
                assert n not in seen_names, f'file {n} in two roles/classes: {seen_names[n]} and {(c, r)}'
                seen_names[n] = (c, r)
        band, guard = set(e['band_az']), set(e['guard_az'])
        assert not band & guard and len(guard) <= 2
        assert all(min(vc.circ(g, b) for b in band) == C['GUARD_DEG'] for g in guard), (c, 'guard is not the adjacent step')
        key = lambda L: {vc.parse_name(n)[2:4] for n in L}
        if e['role'] == 'base':
            tr_az = {vc.parse_name(n)[3] for n in e['train']}
            assert not tr_az & (band | guard), (c, 'training azimuth inside band or guard')
            assert {vc.parse_name(n)[3] for n in e['val']} <= band, (c, 'validation outside the band')
            assert not key(e['train']) & key(e['val']), (c, 'acquisition key shared by train and val')
        else:
            assert e['pool_az'] == [vc.parse_name(n)[3] for n in e['pool']] and len(set(e['pool_az'])) >= C['POOL_MIN_AZ']
        # AUDIT_A m3: the former (dep, az) check of 15-degree roles against test roles could never fire (depressions differ).
        # What it meant is covered by: every name in the role lists has the role's depression (15 / 30 / 45, above), and no
        # file name occurs in two roles or classes (seen_names). Same azimuth at another depression is another pass, by design.
        if root is not None:
            az = [vc.parse_name(n)[3] for n in vc.list_tifs(root, 'train', c)]; A = sorted(set(az))
            assert len(band) >= -(-len(A) // 5) and sum(a in band for a in az) >= C['VAL_MIN_FILES'], (c, 'band size')
            want = {a for a in A if a not in band and min(vc.circ(a, b) for b in band) <= C['GUARD_DEG']}
            assert guard == want, (c, 'guard is not every adjacent 5-degree azimuth', guard, want)
            assert len(A) == e['n_distinct_az']
    return True


def cross_check(folds, joint):
    """Each class's draws are identical across folds where its role is the same, and equal to JOINT's base-role draws."""
    for c, j in joint['classes'].items():
        for m in folds:
            e = m['classes'][c]
            for r in ('train', 'val', 'pool', 'pool_az', 'test30', 'band_az', 'guard_az', 'target_id', 'subclass'):
                if r in e and r in j:
                    assert e[r] == j[r], (c, r, m['fold'])
        roles = [m['classes'][c]['role'] for m in folds]
        assert roles.count('new') == 1, (c, roles)
        t45 = [m['classes'][c]['test45'] for m in folds]
        assert all(t == t45[0] for t in t45), (c, 'test45 differs across folds')


def build(root, out, v6_runs=V6_RUNS, check_v6=True):
    t0 = time.time(); root = os.path.abspath(root)
    G = vc.groups(root)
    if check_v6:
        for f in range(C['N_FOLDS']):
            v6 = json.load(open(f'{v6_runs}/EOC_f{f}/manifest.json'))['config']['unknown']
            assert v6 == G[f], f'groups differ from the V6 manifest at fold {f}'
    types = sorted(sum(G, []))
    D = draws(root, types)
    X = {c: class_xml(root, c, D[c]) for c in types}
    folds = []
    for f in range(C['N_FOLDS']):
        Df = draws(root, types)                                    # recomputed per fold: identity across folds is asserted
        m = fold_manifest(f, G, Df, X, root); validate(m, root); folds.append(m)
    joint = joint_manifest(G, D, X, root); validate(joint, root)
    cross_check(folds, joint)
    for m in folds:
        vc.atomic_json(f'{out}/EOC_f{m["fold"]}.json', m)
    vc.atomic_json(f'{out}/JOINT.json', joint)
    tids = {c: X[c]['target_id'] for c in types}
    vc.write_meta(f'{out}/MANIFESTS', __file__, sys.argv, time.time() - t0,
                  extra=dict(root=root, groups=G, n_xml_read=sum(x['n_xml'] for x in X.values()),
                             target_id=tids, target_ids_unique_across_types=len(set(tids.values())) == len(types),
                             subclass={c: X[c]['subclass'] for c in types},
                             files_sha={**{f'EOC_f{m["fold"]}': m['files_sha'] for m in folds}, 'JOINT': joint['files_sha']},
                             sha256={n: vc.sha256_file(f'{out}/{n}.json') for n in [f'EOC_f{f}' for f in range(8)] + ['JOINT']}))
    return folds, joint


def pixel_dups(root, types=None, loader=None):
    """Hash every drawn 15-degree file (train/val/pool, union per type; files are loaded once). Returns the report dict."""
    import hashlib
    loader = loader or vc.load_image; root = os.path.abspath(root)
    allt = sorted(sum(vc.groups(root), [])); types = types or allt
    D = draws(root, allt); by_hash = {}; n = 0
    for c in types:
        d = D[c]; roles = {}
        for r in ROLES15:
            for nme in d[r]:
                roles.setdefault(nme, []).append(r)
        for nme in sorted(roles):
            assert vc.parse_name(nme)[2] == 15
            p = f'{root}/{vc.EOC}/train/{c}/{nme}'; assert '/train/' in p
            h = hashlib.sha1(loader(p).tobytes()).hexdigest(); n += 1
            by_hash.setdefault(h, []).append(dict(type=c, file=nme, roles=roles[nme]))
    dups = [v for v in by_hash.values() if len(v) > 1]
    cross_type = [v for v in dups if len({x['type'] for x in v}) > 1]
    train_val = [v for v in dups if any('train' in x['roles'] for x in v) and any('val' in x['roles'] for x in v)]
    return dict(n_files_hashed=n, n_types=len(types), n_duplicate_groups=len(dups), n_cross_type_groups=len(cross_type),
                n_train_val_groups=len(train_val), duplicate_groups=dups[:200], ok=not dups,
                note='identical pixels in two different 15-degree files of the drawn train/val/pool sets; pool overlaps train/val '
                     'by name by design and is hashed once per file')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=vc.DATA_ROOT); ap.add_argument('--out', default=f'{vc.RUNS}/manifests')
    ap.add_argument('--pixel-dups', action='store_true'); ap.add_argument('--dups-out', default=f'{vc.PREREG}/pixel_dups_15deg.json')
    A = ap.parse_args(argv)
    if A.pixel_dups:
        t0 = time.time(); r = pixel_dups(A.root); vc.atomic_json(A.dups_out, r)
        vc.write_meta(A.dups_out, __file__, sys.argv if argv is None else argv, time.time() - t0)
        print(f'pixel duplicate groups: {r["n_duplicate_groups"]} ({r["n_files_hashed"]} files) -> {A.dups_out}', flush=True)
        return 0 if r['ok'] else 1
    folds, joint = build(A.root, A.out)
    print(f'manifests: 8 folds + JOINT -> {A.out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
