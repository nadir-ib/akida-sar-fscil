"""V8-C fallback F-X, host part 1 (ADDENDUM_V8C.md section 5.2): inputs for chip extraction of EVERY image of one backbone.
Used only if a bit check (B0 before the freeze, or B on the board) found any differing bit. The board has no TF/cnn2snn, so
the host prepares the inputs exactly as extract_features_v7 does (vd.prep_uint8 of the 128 x 128 images; the pool copies
from vd.np_copies with stream 'copies' = the extraction's) and converts the trunk at the chosen C-lite ceiling.
Writes <out>/<backbone>_fx/:
  trunk.fbz                     converted trunk (cnn2snn, Akida 1.0), saved by akida;
  X_<key>_<i>.npz               prepared inputs (uint8, N x 224 x 224 x 3), at most --shard rows each, keys in the order
                                Ftr, Fva, Fnp, Fnp_aug (flattened as row-major (N, 4)), Fte;
  fsw.npz                       the software features of the same rows (np.packbits, axis 1), for the mismatch count;
  index.json, SHA256SUMS, READY_FX.
Disk: about 2.8 GB raw per backbone before compression; one backbone at a time (sync_v8c.sh push deletes it after the
board has checked the hashes).
Run: python exp/v8c/v8c_fx_export.py RUN_DIR --out DIR [--shard 2000] [--require-freeze]"""
import os, sys, json, argparse, time
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v8c_common as v8

KEYS = (('Xtr', 'Ftr'), ('Xva', 'Fva'), ('Xnp', 'Fnp'), ('Xnp_aug', 'Fnp_aug'), ('Xte', 'Fte'))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=2000); ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv); t0 = time.time(); vc = v8.apply()
    if A.require_freeze:
        v8.verify_freeze8(script=__file__)
    import v7_data as vd
    from cnn2snn import convert, set_akida_version, AkidaVersion
    rd = os.path.abspath(A.run_dir); bb = os.path.basename(rd); od = f'{os.path.abspath(A.out)}/{bb}_fx'
    assert os.path.exists(f'{rd}/arrays.npz'), 'arrays.npz missing: rebuild it with v8c_arrays.py (v8c_run.py fx-export does)'
    v8.require_disk(od, 4.0 if '/dry' not in od else 0.2)
    os.makedirs(od, exist_ok=True)
    ch = json.load(open(f'{rd}/occ/clite_choice.json')); meta = json.load(open(f'{rd}/feat/f_clite.json'))
    seed = int(meta['seed']); d = np.load(f'{rd}/arrays.npz'); Z = np.load(f'{rd}/feat/f_clite.npz')
    assert ch['model_sha256'] == vc.sha256_file(f'{rd}/B1ft/model_quant_trunk.h5')
    q, L, ceil = vd.load_trunk(f'{rd}/B1ft', ch['chosen_ceil'])
    with set_akida_version(AkidaVersion.v1):
        ak = convert(q)
    ak.save(f'{od}/trunk.fbz')
    shards, fsw = [], {}
    for kx, kf in KEYS:
        if kx == 'Xnp_aug':
            X = vd.np_copies(d['Xnp'], seed).reshape(-1, *d['Xnp'].shape[1:]); F = Z['Fnp_aug'].reshape(-1, Z['Fnp_aug'].shape[-1])
        else:
            X = d[kx]; F = Z[kf]
        assert len(X) == len(F), (kx, len(X), len(F))
        fsw[kf] = np.packbits(F.astype(bool), axis=1)
        for i, s in enumerate(range(0, len(X), A.shard)):
            name = f'X_{kf}_{i:03d}.npz'; p = f'{od}/{name}'
            if not os.path.exists(p):
                vc.atomic_npz(p, X=vd.prep_uint8(X[s:s + A.shard]))
            shards.append(dict(name=name, key=kf, start=int(s), stop=int(min(s + A.shard, len(X)))))
    vc.atomic_npz(f'{od}/fsw.npz', **fsw)
    idx = dict(backbone=bb, fold=meta['fold'], seed=seed, ceil=ceil, dim=int(meta['dim']), n_copies=vc.C['N_COPIES'],
               shapes={k: list(Z[k].shape) for _, k in KEYS}, shards=shards,
               model_sha256=ch['model_sha256'], features_sw_sha256=vc.sha256_file(f'{rd}/feat/f_clite.npz'), wall_s=round(time.time() - t0, 1))
    vc.atomic_json(f'{od}/index.json', idx)
    with open(f'{od}/SHA256SUMS', 'w') as fh:
        for n in ['trunk.fbz', 'fsw.npz', 'index.json'] + [s['name'] for s in shards]:
            fh.write(f'{vc.sha256_file(f"{od}/{n}")}  {n}\n')
    open(f'{od}/READY_FX', 'w').write(time.strftime('%FT%TZ', time.gmtime()) + '\n')
    print(f'[{bb}] F-X inputs: {sum(s["stop"] - s["start"] for s in shards)} rows in {len(shards)} shards -> {od}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
