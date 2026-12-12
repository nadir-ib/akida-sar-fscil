"""V8-C export of one backbone for the board (ADDENDUM_V8C.md section 5, step E). Host only (needs TF and cnn2snn, which
the board lacks). Writes <out>/<backbone>/:
  trunk.fbz          the B1-ft trunk at the chosen C-lite ceiling, converted (cnn2snn, Akida 1.0) and saved by akida;
  bitcheck.npz       X (N, 224, 224, 3) uint8 = vd.prep_uint8 of the pre-registered rows, F (N, 2048) uint8 = the rows of
                     feat/f_clite.npz, src (row provenance); N = 1,000 test + 1,000 pool items + 500 training rows;
  f_clite.npz/.json  the backbone's features (for the board arms);
  SHA256SUMS, READY.
Before writing READY it reloads trunk.fbz with akida (software) and asserts that its forward of X equals F bit for bit,
so the board compares the chip against exactly the file it runs.
--fx (fallback F-X, after v8c_fx_assemble.py): trunk.fbz + chip features + FX_FEATURES marker, no bit-check rows.
Run: python exp/v8c/v8c_export_board.py RUN_DIR --out DIR [--dry] [--fx] [--require-freeze]"""
import os, sys, json, argparse, time, hashlib, shutil
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v8c_common as v8


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--out', required=True)
    ap.add_argument('--dry', action='store_true'); ap.add_argument('--require-freeze', action='store_true')
    ap.add_argument('--fx', action='store_true', help='F-X: chip features; export trunk and features only (no bit check)')
    A = ap.parse_args(argv); t0 = time.time(); vc = v8.apply()
    if A.require_freeze:
        v8.verify_freeze8(script=__file__)
    import v7_data as vd
    import akida
    from cnn2snn import convert, set_akida_version, AkidaVersion
    rd = os.path.abspath(A.run_dir); bb = os.path.basename(rd); od = f'{os.path.abspath(A.out)}/{bb}'
    os.makedirs(od, exist_ok=True)
    ch = json.load(open(f'{rd}/occ/clite_choice.json')); meta = json.load(open(f'{rd}/feat/f_clite.json'))
    Z = np.load(f'{rd}/feat/f_clite.npz'); d = np.load(f'{rd}/arrays.npz'); seed = int(meta['seed'])
    q, L, ceil = vd.load_trunk(f'{rd}/B1ft', ch['chosen_ceil'])
    with set_akida_version(AkidaVersion.v1):
        ak = convert(q)
    ak.save(f'{od}/trunk.fbz')
    if A.fx:                                                         # F-X: the features ARE chip features; no bit check
        assert os.path.exists(f'{rd}/FX_ASSEMBLED') and meta.get('v8c_backend') == 'chip (fallback)'
        for n in ('f_clite.npz', 'f_clite.json'):
            shutil.copy2(f'{rd}/feat/{n}', f'{od}/{n}')
        info = dict(backbone=bb, fold=meta['fold'], seed=seed, ceil=ceil, fx=True, features_sha256=vc.sha256_file(f'{rd}/feat/f_clite.npz'))
        v8.vc.atomic_json(f'{od}/export.json', info)
        with open(f'{od}/SHA256SUMS', 'w') as fh:
            for n in ('trunk.fbz', 'f_clite.npz', 'f_clite.json', 'export.json'):
                fh.write(f'{vc.sha256_file(f"{od}/{n}")}  {n}\n')
        open(f'{od}/FX_FEATURES', 'w').write('chip features (F-X)\n')
        open(f'{od}/READY', 'w').write(time.strftime('%FT%TZ', time.gmtime()) + '\n')
        print(f'[{bb}] F-X features exported for the board -> {od}', flush=True); return 0
    bc = v8.cfg()['dry']['bitcheck'] if A.dry else v8.cfg()['bitcheck']
    n_te, n_np, n_tr = len(Z['Fte']), int(Z['Fnp'].shape[0]) * (1 + vc.C['N_COPIES']), len(Z['Ftr'])
    te, po, tr = v8.bitcheck_rows(seed, n_te, n_np, n_tr, min(bc['n_test'], n_te), min(bc['n_pool'], n_np), min(bc['n_train'], n_tr))
    Xn = d['Xnp']; Xcop = vd.np_copies(Xn, seed)                     # (N, 4, 128, 128, 1), stream 'copies' as extraction
    Xall_np = np.concatenate([Xn[:, None], Xcop], 1).reshape(-1, *Xn.shape[1:])
    Fall_np = np.concatenate([Z['Fnp'][:, None], Z['Fnp_aug']], 1).reshape(-1, Z['Fnp'].shape[1])
    X = np.concatenate([d['Xte'][te], Xall_np[po], d['Xtr'][tr]])
    F = np.concatenate([Z['Fte'][te], Fall_np[po], Z['Ftr'][tr]]).astype(np.uint8)
    src = np.array([f'Fte:{i}' for i in te] + [f'pool:{i}' for i in po] + [f'Ftr:{i}' for i in tr])
    Xp = vd.prep_uint8(X)
    ak2 = akida.Model(f'{od}/trunk.fbz')                             # the exact file the board maps
    Zs = np.concatenate([ak2.forward(Xp[i:i + 128]) for i in range(0, len(Xp), 128)]).reshape(len(Xp), -1).astype(np.uint8)
    if not np.array_equal(Zs, F):
        raise SystemExit(f'trunk.fbz software forward differs from f_clite on {int((Zs != F).any(1).sum())} rows; not exported')
    v8.vc.atomic_npz(f'{od}/bitcheck.npz', X=Xp, F=F, src=src)
    for n in ('f_clite.npz', 'f_clite.json'):
        shutil.copy2(f'{rd}/feat/{n}', f'{od}/{n}')
    info = dict(backbone=bb, fold=meta['fold'], seed=seed, ceil=ceil, n_rows=int(len(F)), n_test=int(len(te)), n_pool=int(len(po)),
                n_train=int(len(tr)), fbz_reload_equal=True, model_sha256=vc.sha256_file(f'{rd}/B1ft/model_quant_trunk.h5'),
                features_sha256=vc.sha256_file(f'{rd}/feat/f_clite.npz'), dry=A.dry, wall_s=round(time.time() - t0, 1))
    v8.vc.atomic_json(f'{od}/export.json', info)
    with open(f'{od}/SHA256SUMS', 'w') as fh:
        for n in ('trunk.fbz', 'bitcheck.npz', 'f_clite.npz', 'f_clite.json', 'export.json'):
            fh.write(f'{vc.sha256_file(f"{od}/{n}")}  {n}\n')
    open(f'{od}/READY', 'w').write(time.strftime('%FT%TZ', time.gmtime()) + '\n')
    print(f'[{bb}] exported for the board: {len(F)} bit-check rows -> {od}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
