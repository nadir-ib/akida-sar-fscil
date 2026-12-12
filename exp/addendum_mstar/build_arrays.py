"""Addendum V7-M arrays (V7_SCHEMA keys) from the frozen manifest. Every image goes through mstar_common.load_image_m:
15 deg test images are opened only after the addendum freeze check passes in this process (--require-freeze is
mandatory for the real run). Guard files are never loaded. Pixel-duplicate check across roles (abort, V7 A11.3).
Output RUN/arrays.npz: Xtr ytr tr_az Xva yva va_az (base 0..3), Xnp ynp pool_az (new, LOCAL labels 0..5 in session order),
Xte yte (all 10 serials, global labels 0..9); RUN/arrays.meta.json (seed, types, hashes). Prints no accuracy.
Run: python exp/addendum_mstar/build_arrays.py --require-freeze [--root R --manifest F --run-dir D]"""
import os, sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import mstar_common as mc
import make_manifest as mm
import v7_common as vc
import v7_data as vd

ROLES = [('train', 'train', 'Xtr', 'ytr', 'train_az', 'tr_az'), ('val', 'train', 'Xva', 'yva', 'val_az', 'va_az'),
         ('pool', 'train', 'Xnp', 'ynp', 'pool_az', 'pool_az'), ('test', 'test', 'Xte', 'yte', None, None)]


def build(man, root=None, freeze_check=None):
    root = root or mc.ROOT_M; arr, hashes = {}, {}
    cl = sorted(man['classes'].items(), key=lambda kv: kv[1]['id'])
    assert [e['id'] for _, e in cl] == list(range(mc.NC))
    assert [c for c, _ in cl] == [c for c, _ in mc.BASE + mc.NOVEL]
    for role, split, kx, ky, kaz_m, kaz in ROLES:
        rows = []
        for c, e in cl:
            if role not in e:
                continue
            lab = e['id'] - mc.NB if role == 'pool' else e['id']
            azs = e[kaz_m] if kaz_m else [None] * len(e[role])
            rows += [(f'{root}/{split}/{c}/{n}', lab, a) for n, a in zip(e[role], azs)]
        X = np.empty((len(rows), 128, 128, 1), np.uint8); hs = []
        for i, (p, _, _) in enumerate(rows):
            im = mc.load_image_m(p, root=root, freeze_check=freeze_check)
            assert im.shape == (128, 128) and im.dtype == np.uint8, (p, im.shape)
            X[i, ..., 0] = im; hs.append(hashlib.sha1(im.tobytes()).hexdigest())
        arr[kx] = X; arr[ky] = np.array([r[1] for r in rows], np.int32); hashes[role] = hs
        if kaz:
            arr[kaz] = np.array([r[2] for r in rows], np.int32)
    within = vd.dup_check(hashes)                                   # aborts on a cross-role pixel duplicate
    assert sorted(set(arr['ytr'].tolist())) == list(range(mc.NB)) and sorted(set(arr['ynp'].tolist())) == list(range(mc.NN))
    assert sorted(set(arr['yte'].tolist())) == list(range(mc.NC))
    return arr, within


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=None); ap.add_argument('--manifest', default=mc.MANIFEST)
    ap.add_argument('--run-dir', default=mc.RUN); ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv); t0 = time.time()
    freeze_sha = None
    if A.require_freeze:
        mc.verify_freeze_m(script=__file__); freeze_sha = mc.freeze_sha_m()
    out = f'{A.run_dir}/arrays.npz'
    if vc.validate_output(out) and os.path.exists(f'{A.run_dir}/arrays.meta.json'):
        print(f'{out} exists; not rebuilt', flush=True); return 0
    man = mm.load(A.manifest)
    arr, within = build(man, A.root)
    vc.atomic_npz(out, **arr)
    meta = dict(kind='mstar', protocol=mc.PROTOCOL_TAG, seed=mc.SEED_M, fold=None, base_types=man['base_types'],
                new_types=man['new_types'], session_order=man['session_order'], npz_sha256=vc.sha256_file(out),
                manifest=os.path.relpath(os.path.abspath(A.manifest), mc.REPO), files_sha=man['files_sha'],
                manifest_sha256=vc.sha256_file(A.manifest), n={k: int(len(v)) for k, v in arr.items() if k[0] == 'X'},
                within_role_pixel_dups=within, sha={k: vc.sha_array(v) for k, v in arr.items()}, freeze_sha256=freeze_sha)
    vc.atomic_json(f'{A.run_dir}/arrays.meta.json', meta)
    vc.write_meta(f'{A.run_dir}/arrays_build.json', __file__, sys.argv if argv is None else argv, time.time() - t0,
                  extra=dict(addendum_freeze_sha256=freeze_sha))
    print(f'arrays written: {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
