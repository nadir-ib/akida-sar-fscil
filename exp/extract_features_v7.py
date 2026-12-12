"""V7 binary features, B1-ft only (c1 PLAN §4.5, D-11, D-14; FINAL_PLAN A8, A11.7, A18; V7_SCHEMA). From exp/extract_features_v6.py.
Chip work runs under v7_common.chip_lock(); passes == [2] is asserted (V6 B1ft gave [2]).
  --train-only --ceil C --out occ/occ_C.json [--occ-subset 50]: occupancy on a fixed subset of base-train images per class
      (stream 'occ'); A8: base-val features are also extracted and the host NCM base-validation accuracy at this ceiling
      (prototypes from the subset) is written to the json only, never printed.
  --choose DIR: C-lite choice (A11.7): all 5 grid files DIR/occ_{c}.json must exist; closest mean occupancy to 0.17,
      tie -> smaller ceiling; writes DIR/clite_choice.json (with the A8 values at the chosen ceiling and at 1.0).
  full (--clite DIR/clite_choice.json | --ceil C) --out feat/f_clite.npz: every array of arrays.npz that exists, among
      Ftr ytr tr_az Fva yva va_az Fnp ynp pool_az Fnp_aug (4 circular +-8 px copies, stream 'copies', V6 rule) Fte yte Fte45 yte45,
      uint8 {0,1}; meta json (same name .json): fold, seed, n_base, n_new, dim, ceil, W_vendor, base_types, new_types, passes, sha.
Restartable: the chip toolchain may segfault; every feature array is checkpointed atomically (feat/.part_*.npz) and reused when
model, ceiling and input match. Prints no accuracy.
Run: python exp/extract_features_v7.py RUN_DIR [--model DIR] (--train-only --ceil C | --choose DIR | --clite F) --out OUT"""
import os, sys, json, argparse, time, hashlib
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_common as vc
import v7_data as vd

C = vc.C
FEAT = [('Xtr', 'Ftr'), ('Xva', 'Fva'), ('Xnp', 'Fnp'), ('Xte', 'Fte'), ('Xte45', 'Fte45')]
LABELS = ['ytr', 'tr_az', 'yva', 'va_az', 'ynp', 'pool_az', 'yte', 'yte45']


def choose(d):
    rows = []
    for c in C['CEIL_GRID']:
        p = f'{d}/occ_{c}.json'
        assert os.path.exists(p), f'missing grid file {p}'
        r = json.load(open(p)); assert float(r['ceil']) == float(c) and 0 <= r['occupancy_train'] <= 1, p; rows.append(r)
    for k in ('model_sha256', 'seed', 'n_per_class', 'subset_sha'):           # AUDIT_A m6: one model, one subset
        assert len({str(r[k]) for r in rows}) == 1, f'occ files disagree on {k}'
    best = min(rows, key=lambda r: (abs(r['occupancy_train'] - C['OCC_TARGET']), r['ceil']))
    assert best['ceil'] in C['CEIL_GRID']
    a8 = {str(r['ceil']): r['A8'] for r in rows if r['ceil'] in (best['ceil'], 1.0)}
    res = dict(chosen_ceil=float(best['ceil']), model_sha256=rows[0]['model_sha256'], seed=rows[0]['seed'], rule='closest mean occupancy to 0.17 on the occ subset; tie -> smaller ceiling',
               target=C['OCC_TARGET'], occupancy={str(r['ceil']): r['occupancy_train'] for r in rows},
               A8_ncm_base_val={'chosen': a8[str(best['ceil'])], '1.0': a8['1.0']})
    vc.atomic_json(f'{d}/clite_choice.json', res)
    return res


def ncm_base_val(Fp, yp, Fv, yv, NB):
    """A8 diagnostic: cosine NCM on binary features, exact tie credit (v7_common.evaluate). Written to file only."""
    P = np.stack([Fp[yp == c].mean(0) for c in range(NB)]).astype(np.float32)
    P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    Q = Fv.astype(np.float32); Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    e = vc.evaluate(Q @ P.T, yv, range(NB), range(NB), [], per_class=False)
    return dict(exp=e['all']['exp'], argmax=e['all']['argmax'], n_val=e['all']['n'], n_proto=int(len(Fp)),
                prototypes='occ subset (base train)')


class Chip:
    """Mapped trunk on the AKD1500. Create only while holding vc.chip_lock(); call close() before the lock is released."""
    def __init__(self, model_dir, ceil):
        from cnn2snn import convert, set_akida_version, AkidaVersion
        self.q, self.L, self.ceil = vd.load_trunk(model_dir, ceil)
        with set_akida_version(AkidaVersion.v1):
            self.ak = convert(self.q)
        self.ak.map(vc.chip_device(), hw_only=True)
        self.passes = [len(s.passes) for s in self.ak.sequences]
        assert self.passes == [2], f'unexpected mapping {self.passes}'
        self.n = 0; self.t = 0.0

    def __call__(self, X):
        t0 = time.perf_counter()
        Z = np.concatenate([self.ak.forward(vd.prep_uint8(X[i:i + 128])) for i in range(0, len(X), 128)]).reshape(len(X), -1)
        assert set(np.unique(Z).tolist()) <= {0, 1}, 'spike-generator output not binary'
        self.t += time.perf_counter() - t0; self.n += len(X)
        return Z.astype(np.uint8)

    def close(self):
        """Release the device explicitly (the akida model holds it) so that it is free before chip.lock is released."""
        import gc
        self.ak = None; gc.collect()


def main(argv=None):
    """Chip modes hold chip.lock from before the device is opened until after it is released."""
    try:
        return _main(argv)
    finally:
        if _CHIP is not None:
            _CHIP.close()
        if _LOCK is not None:
            _LOCK.close()


_CHIP = _LOCK = None


def occ_subset(ytr, seed, n):
    g = vc.stream('occ', seed)
    return np.sort(np.concatenate([g.choice(np.where(ytr == c)[0], n, replace=False) for c in range(int(ytr.max()) + 1)]))


def part(path_dir, name, key, fn):
    """Checkpointed feature array: reuse feat/.part_{name}.npz when its key matches, else compute and write atomically."""
    p = f'{path_dir}/.part_{name}.npz'
    if os.path.exists(p):
        z = np.load(p)
        if str(z['key']) == key:
            return z['F']
    F = fn(); vc.atomic_npz(p, F=F, key=np.array(key)); return F


def _main(argv=None):
    global _CHIP, _LOCK
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir', nargs='?'); ap.add_argument('--model'); ap.add_argument('--out')
    ap.add_argument('--train-only', action='store_true'); ap.add_argument('--occ-subset', type=int, default=C['OCC_PER_CLASS'])
    ap.add_argument('--choose'); g = ap.add_mutually_exclusive_group(); g.add_argument('--clite'); g.add_argument('--ceil', type=float)
    ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv); t_wall = time.time(); argv_ = sys.argv if argv is None else argv
    freeze_sha = vd.require_freeze(A.require_freeze, __file__)
    if A.choose:
        r = choose(A.choose)
        if freeze_sha:
            r['freeze_sha256'] = freeze_sha; vc.atomic_json(f'{A.choose}/clite_choice.json', r)
        print(f'C-lite choice written: {A.choose}/clite_choice.json', flush=True); return 0
    rd = os.path.abspath(A.run_dir); model = os.path.abspath(A.model or f'{rd}/B1ft')
    meta_a = json.load(open(f'{rd}/arrays.meta.json')); seed = int(meta_a['seed'])
    if meta_a.get('kind') == 'fold':
        assert seed == vc.fold_seed(meta_a['fold']), (seed, meta_a['fold'])
    d = np.load(f'{rd}/arrays.npz')
    ch = json.load(open(A.clite)) if A.clite else None
    ceil = A.ceil if A.ceil is not None else (ch['chosen_ceil'] if ch else None)
    assert A.out and ceil is not None and (ch is None or ceil in C['CEIL_GRID']), ceil
    model_sha = vc.sha256_file(f'{model}/model_quant_trunk.h5')
    if ch is not None:                                         # AUDIT_A m6: the features use the chosen model and ceiling
        assert ch['model_sha256'] == model_sha and int(ch['seed']) == seed, 'clite_choice.json is from another model or fold'
    _LOCK = vc.chip_lock()                                     # released only after the device (main's finally)
    chip = _CHIP = Chip(model, ceil)
    NB = int(d['ytr'].max()) + 1
    if A.train_only:
        ix = occ_subset(d['ytr'], seed, A.occ_subset)
        Fs = chip(d['Xtr'][ix]); Fv = chip(d['Xva'])
        res = dict(ceil=chip.ceil, occupancy_train=float(Fs.mean()), n_per_class=A.occ_subset, n=int(len(ix)),
                   subset_sha=vc.sha_array(ix), dim=int(Fs.shape[1]), passes=chip.passes, seed=seed, model_sha256=model_sha,
                   ms_per_img=round(1000 * chip.t / chip.n, 2), A8=ncm_base_val(Fs, d['ytr'][ix], Fv, d['yva'], NB))
        vc.atomic_json(A.out, res); vc.write_meta(A.out, __file__, argv_, time.time() - t_wall, extra=dict(freeze_sha256=freeze_sha))
        print(f'[train-only] ceiling {chip.ceil}: occupancy written to {A.out}', flush=True); return 0
    out_dir = os.path.dirname(os.path.abspath(A.out)); os.makedirs(out_dir, exist_ok=True)
    out = {}
    for kx, kf in FEAT:
        if kx in d.files:
            key = hashlib.sha256(f'{model_sha}|{chip.ceil}|{vc.sha_array(d[kx])}|{kf}'.encode()).hexdigest()
            out[kf] = part(out_dir, kf, key, lambda: chip(d[kx]))
            print(f'{kf} {len(out[kf])}', flush=True)
    if 'Xnp' in d.files:
        Xn = d['Xnp']; key = hashlib.sha256(f'{model_sha}|{chip.ceil}|{vc.sha_array(Xn)}|Fnp_aug|{seed}'.encode()).hexdigest()
        out['Fnp_aug'] = part(out_dir, 'Fnp_aug', key, lambda: chip(vd.np_copies(Xn, seed).reshape(-1, *Xn.shape[1:])))\
            .reshape(len(Xn), C['N_COPIES'], -1)
    for k in LABELS:
        if k in d.files:
            out[k] = d[k].astype(np.int32)
    vc.atomic_npz(A.out, **out)
    meta = dict(fold=meta_a.get('fold'), kind=meta_a.get('kind'), seed=seed, n_base=NB, n_new=len(meta_a.get('new_types', [])),
                dim=int(out['Ftr'].shape[1]), ceil=chip.ceil, W_vendor=vc.vendor_w(out['Ftr']), base_types=meta_a['base_types'],
                new_types=meta_a.get('new_types', []), passes=chip.passes, sha={k: vc.sha_array(v) for k, v in out.items()},
                occupancy_train=float(out['Ftr'].mean()), model=model, model_sha256=model_sha, clite=A.clite,
                arrays_sha256=meta_a.get('npz_sha256'), manifest=meta_a.get('manifest'), manifest_files_sha=meta_a.get('files_sha'),
                manifest_sha256=meta_a.get('manifest_sha256'), clite_chosen_ceil=ch['chosen_ceil'] if ch else None,
                freeze_sha256=freeze_sha, ms_per_img=round(1000 * chip.t / max(chip.n, 1), 2), n_chip_images=chip.n,
                akida=__import__('akida').__version__)
    vc.atomic_json(A.out[:-4] + '.json', meta)
    vc.write_meta(A.out, __file__, argv_, time.time() - t_wall)
    for kf in list(out) + ['Fnp_aug']:
        p = f'{out_dir}/.part_{kf}.npz'
        if os.path.exists(p):
            os.unlink(p)
    print(f'features written: {A.out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
