"""V7 arrays (c1 PLAN §4.3, R13; FINAL_PLAN A6, A11.3; V7_SCHEMA). From exp/atrnet_pipeline_v6.py, without any draw:
loads exactly the files of the frozen manifest, through v7_common.load_image only (test images are refused before the freeze).
On the real root: verify_freeze() for this script and the manifest's SHA-256 must be listed in FREEZE_V7.sha256.
--root/--freeze: a synthetic ATRNet-format tree with its own freeze file (tests). A pixel-identical image in two roles aborts.
Output <out-root>/EOC_f{f}/arrays.npz: Xtr ytr tr_az Xva yva va_az Xnp ynp pool_az Xte yte Xte45 yte45 (images uint8 (N,128,128,1));
'joint' -> <out-root>/JOINT/arrays.npz: Xtr ytr tr_az Xva yva va_az Xte yte (40 classes, sorted). Meta: arrays.meta.json.
--base-only --out DIR (A12 pilot, allowed before the freeze): base-role train/val images of the fold only
(Xtr ytr tr_az Xva yva va_az) -> DIR/arrays.npz; no pool or test path is ever formed; DIR must not be a fold directory.
Run: python exp/atrnet_pipeline_v7.py {0..7|joint} [--root R --freeze F --manifest-dir D --out-root O] | F --base-only --out DIR"""
import os, sys, re, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_common as vc
from v7_data import load_manifest, load_roles, dup_check, JOINT_SEED
from v7_make_manifests import validate

ROLES = dict(fold=('train', 'val', 'pool', 'test30', 'test45'), joint=('train', 'val', 'test30'))


def listed_sha(path, freeze_file, repo=vc.REPO):
    """The file must be listed in the freeze file (verify_freeze has already checked every listed hash)."""
    ap_ = os.path.abspath(path)
    for line in open(freeze_file):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        h, p = line.split(None, 1); p = p.lstrip('*')
        if os.path.abspath(p if os.path.isabs(p) else os.path.join(repo, p)) == ap_:
            if vc.sha256_file(ap_) != h:
                raise vc.FreezeError(f'manifest hash mismatch: {path}')
            return h
    raise vc.FreezeError(f'manifest not in freeze file: {path}')


def freeze_gate(manifest, root, freeze):
    if os.path.realpath(root) == os.path.realpath(vc.DATA_ROOT):
        if freeze not in (None, vc.FREEZE_FILE):
            raise vc.FreezeError('the real data root accepts only the project freeze file')
        vc.verify_freeze(script=__file__); freeze = vc.FREEZE_FILE
    else:
        if not freeze:
            raise vc.FreezeError('--freeze is required for a non-default root')
        vc.verify_freeze(freeze_file=freeze)
    return freeze, listed_sha(manifest, freeze)


def base_only(A, kind, mpath, t0, argv):
    """A12 pilot arrays: base-role 15-degree train/val images only; no freeze needed because no test or pool image is read."""
    assert kind == 'fold' and A.out, '--base-only needs a fold number and --out DIR'
    out_dir = os.path.abspath(A.out)
    assert not re.search(r'/(EOC_f\d+|JOINT)(/|$)', out_dir + '/'), 'pilot arrays must not go into a fold directory'
    m = load_manifest(mpath); validate(m)
    assert m['fold'] == int(A.fold) and os.path.realpath(m['root']) == os.path.realpath(A.root)
    arr, hashes = load_roles(m, A.root, ('train', 'val'))
    assert set(arr) == {'Xtr', 'ytr', 'tr_az', 'Xva', 'yva', 'va_az'} and int(arr['ytr'].max()) == vc.C['N_BASE'] - 1
    dups = dup_check(hashes); out = f'{out_dir}/arrays.npz'
    vc.atomic_npz(out, **arr)
    vc.write_meta(out, __file__, sys.argv if argv is None else argv, time.time() - t0,
                  extra=dict(kind='base_only_pilot', fold=m['fold'], seed=m['seed'], manifest=os.path.abspath(mpath),
                             manifest_sha256=vc.sha256_file(mpath), files_sha=m['files_sha'], root=os.path.abspath(A.root),
                             n={k: int(len(v)) for k, v in arr.items()}, sha={k: vc.sha_array(v) for k, v in arr.items()},
                             pixel_dups_within_role=dups))
    print(f'[EOC_f{m["fold"]} base-only] Xtr {len(arr["Xtr"])} Xva {len(arr["Xva"])} -> {out}', flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('fold'); ap.add_argument('--root', default=vc.DATA_ROOT); ap.add_argument('--freeze')
    ap.add_argument('--manifest-dir', default=f'{vc.RUNS}/manifests'); ap.add_argument('--out-root', default=vc.RUNS)
    ap.add_argument('--base-only', action='store_true'); ap.add_argument('--out')
    A = ap.parse_args(argv); t0 = time.time()
    kind = 'joint' if A.fold == 'joint' else 'fold'
    name = 'JOINT' if kind == 'joint' else f'EOC_f{int(A.fold)}'
    mpath = f'{A.manifest_dir}/{name}.json'
    if A.base_only:
        return base_only(A, kind, mpath, t0, argv)
    freeze, msha = freeze_gate(mpath, A.root, A.freeze)          # before anything else is read
    m = load_manifest(mpath)
    assert m['kind'] == kind and os.path.realpath(m['root']) == os.path.realpath(A.root), (m['kind'], m['root'], A.root)
    if kind == 'fold':
        assert m['fold'] == int(A.fold)
    validate(m)
    arr, hashes = load_roles(m, A.root, ROLES[kind])
    dups_within = dup_check(hashes)
    out = f'{A.out_root}/{name}/arrays.npz'
    vc.atomic_npz(out, **arr)
    extra = dict(kind=kind, fold=m.get('fold'), seed=m['seed'] if kind == 'fold' else JOINT_SEED,
                 base_types=m.get('base_types', m.get('types')), new_types=m.get('new_types', []),
                 manifest=os.path.abspath(mpath), manifest_sha256=msha, files_sha=m['files_sha'], freeze_file=freeze,
                 root=os.path.abspath(A.root), n={k: int(len(v)) for k, v in arr.items()},
                 sha={k: vc.sha_array(v) for k, v in arr.items()}, pixel_dups_within_role=dups_within,
                 npz_sha256=vc.sha256_file(out))
    vc.write_meta(out, __file__, sys.argv if argv is None else argv, time.time() - t0, extra=extra)
    print(f'[{name}] arrays written: ' + ' '.join(f'{k} {len(v)}' for k, v in arr.items() if k[0] == 'X'), flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except vc.FreezeError as e:
        print(f'FREEZE CHECK FAILED: {e}', file=sys.stderr); sys.exit(3)
