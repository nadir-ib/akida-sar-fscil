"""V8-C arrays for one fold (ADDENDUM_V8C.md section 4, step A). Loads exactly the manifest's files through
v7_common.load_image (v7_data.load_roles, unchanged), so a test_30 image can be opened only after FREEZE_V8C.sha256
verifies; aborts if one image's pixels appear in two roles (v7_data.dup_check). Writes runs_v8c/arrays/EOC_f{f}/arrays.npz
(Xtr ytr tr_az Xva yva va_az Xnp ynp pool_az Xte yte; no 45-degree set) and hard-links it into each backbone directory
EOC_f{f}_s{k}/ (the V7 step scripts read RUN_DIR/arrays.npz and RUN_DIR/arrays.meta.json).
--dry: the manifest's 'test30' role holds 15-degree pseudo-test files (v8c_make_manifests.py --dry); no freeze needed.
Run: python exp/v8c/v8c_arrays.py FOLD [--manifest-dir D] [--root-out R] [--dry]"""
import os, sys, json, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v8c_common as v8
import v7_common as vc
import v7_data as vd
from v7_data import files_sha
from v8c_make_manifests import validate8

ROLES = ('train', 'val', 'pool', 'test30')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('fold', type=int); ap.add_argument('--manifest-dir'); ap.add_argument('--root-out')
    ap.add_argument('--dry', action='store_true')
    A = ap.parse_args(argv); t0 = time.time()
    root_out = os.path.abspath(A.root_out or v8.RUNS8)
    v8.apply(root=root_out)
    mdir = A.manifest_dir or f'{root_out}/manifests'; mpath = f'{mdir}/EOC_f{A.fold}.json'
    m = json.load(open(mpath))
    assert m['protocol'] == 'ADDENDUM_V8C' and m['kind'] == 'fold' and m['fold'] == A.fold
    assert files_sha(m['classes']) == m['files_sha'] and bool(m['dry']) == A.dry, 'manifest/dry mismatch'
    validate8(m, A.dry)
    if A.dry:
        assert '/dry' in root_out, 'dry output must lie under a directory containing /dry'
        vd.SPLIT = dict(vd.SPLIT, test30='train')         # pseudo-test files are 15-degree training files (dry only)
        msha = vc.sha256_file(mpath)
    else:
        v8.verify_freeze8(script=__file__)                 # before any test image is read
        rel = os.path.relpath(mpath, v8.REPO)
        listed = {l.split(None, 1)[1].strip().lstrip('*'): l.split()[0] for l in open(v8.FREEZE8) if l.strip() and not l.startswith('#')}
        assert listed.get(rel) == vc.sha256_file(mpath), f'manifest not in the V8-C freeze file: {rel}'
        msha = listed[rel]
    arr, hashes = vd.load_roles(m, m['root'], ROLES)
    dups = vd.dup_check(hashes)
    assert arr['Xte'].shape[0] == sum(len(e['test30']) for e in m['classes'].values())
    fd = f'{root_out}/arrays/EOC_f{A.fold}'; out = f'{fd}/arrays.npz'
    vc.atomic_npz(out, **arr)
    meta = dict(kind='fold', fold=A.fold, seed=m['seed'], base_types=m['base_types'], new_types=m['new_types'],
                manifest=os.path.abspath(mpath), manifest_sha256=msha, files_sha=m['files_sha'], dry=A.dry,
                n={k: int(len(v)) for k, v in arr.items()}, sha={k: vc.sha_array(v) for k, v in arr.items()},
                test_counts={c: len(e['test30']) for c, e in m['classes'].items()},
                pixel_dups_within_role=dups, npz_sha256=vc.sha256_file(out),
                note='V8-C arrays: no 45-degree set; the V7 schema slot Fte45 is filled by v8c_alias45.py with a copy of Fte')
    vc.atomic_json(f'{fd}/arrays.meta.json', meta)
    vc.write_meta(f'{fd}/arrays_build.json', __file__, sys.argv if argv is None else argv, time.time() - t0)
    for k in range(v8.cfg()['backbones_per_fold'] if not A.dry else len(v8.cfg()['dry']['backbones'])):
        bd = f'{root_out}/{v8.bb_name(A.fold, k)}'; os.makedirs(bd, exist_ok=True)
        for n in ('arrays.npz', 'arrays.meta.json'):
            dst = f'{bd}/{n}'
            if os.path.exists(dst):
                assert vc.sha256_file(dst) == vc.sha256_file(f'{fd}/{n}'), f'{dst} differs from the fold arrays'
            else:
                os.link(f'{fd}/{n}', dst)
    print(f'[EOC_f{A.fold}] arrays: ' + ' '.join(f'{k} {len(v)}' for k, v in arr.items() if k[0] == 'X'), flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except vc.FreezeError as e:
        print(f'FREEZE CHECK FAILED: {e}', file=sys.stderr); sys.exit(3)
