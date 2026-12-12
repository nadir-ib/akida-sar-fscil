"""V7 joint-training reference (c1 PLAN §4.9, R7, D-JOINT). ONE fold-independent 40-class fine-tune on the JOINT manifest
(base-role draws of all 40 types: 160 train / 40 band-validation per type), then per fold f the G_f slice of:
  (a) the 40-way fine-tune head on test_30 (keras, CPU), (b) binary cosine NCM with all 160 training images per class
  (chip features at the JOINT C-lite ceiling). Reference only; never part of the incremental comparison.
Post-freeze on the real root (the pipeline step enforces the freeze); a synthetic root is allowed for tests.
Steps (each skipped when its output validates; chip/CPU steps retried only on a signal or timeout, R11):
  arrays -> B1ft (--joint) -> occ grid -> choose -> features -> evaluation -> <out-root>/JOINT/joint_reference.json
Inner timeouts per try: fine-tune 9.14 h (3 tries), chip steps 6 h (5 tries; rc 75 = lock held is retried). The outer
timeout set by the runner must cover the sum of the inner tries. --require-freeze is implied on the real root.
Prints no accuracy.
Run: python exp/v7_joint_reference.py [--root R --freeze F --manifest-dir D --out-root O --max-epochs N --occ-subset 50]"""
import os, sys, json, argparse, time
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_common as vc
import v7_data as vd

C = vc.C
EXP = os.path.dirname(os.path.abspath(__file__))
FT_TIMEOUT = 8 * 3600 * 40 / 35                                # >= a fold fine-tune's 8 h, scaled to 40/35 classes (AUDIT_A M4)
ARRAYS_TIMEOUT = 4 * 3600                                       # as the fold arrays step (§15.1; PREFREEZE MINOR-6)
CHIP_TIMEOUT = 6 * 3600                                         # per chip try: lock wait (<= V7_CHIP_WAIT 4 h) + extraction


def cosine_ncm(Ftr, ytr, F, NC):
    P = np.stack([Ftr[ytr == c].mean(0) for c in range(NC)]).astype(np.float32)
    P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    Q = F.astype(np.float32); Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    return Q @ P.T


def head_scores(model_dir, X, chunk=512):
    q, L, _ = vd.load_trunk(model_dir)
    W = np.load(f'{model_dir}/head.npy').astype(np.float32)
    return np.concatenate([q.predict(vd.prep_uint8(X[i:i + chunk]), verbose=0, batch_size=64).reshape(len(X[i:i + chunk]), -1)
                           @ W for i in range(0, len(X), chunk)]).astype(np.float32)


def evaluate_slices(jm, S_head, S_ncm, yte):
    out = {}
    for f, s in sorted(jm['fold_slices'].items(), key=lambda kv: int(kv[0])):
        new = s['new_ids']; base = [i for i in range(C['N_TYPES']) if i not in new]
        out[f] = dict(new_types=s['new_types'], new_ids=new,
                      head=vc.evaluate(S_head, yte, range(C['N_TYPES']), base, new),
                      ncm_binary=vc.evaluate(S_ncm, yte, range(C['N_TYPES']), base, new))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=vc.DATA_ROOT); ap.add_argument('--freeze')
    ap.add_argument('--manifest-dir', default=f'{vc.RUNS}/manifests'); ap.add_argument('--out-root', default=vc.RUNS)
    ap.add_argument('--max-epochs', type=int, default=C['FT']['max_epochs'])
    ap.add_argument('--occ-subset', type=int, default=C['OCC_PER_CLASS'])
    ap.add_argument('--require-freeze', action='store_true'); ap.add_argument('--ft-timeout', type=float, default=FT_TIMEOUT)
    A = ap.parse_args(argv); t0 = time.time()
    real = os.path.realpath(A.root) == os.path.realpath(vc.DATA_ROOT)
    freeze_sha = vd.require_freeze(A.require_freeze or real, __file__)
    rf = ['--require-freeze'] if (A.require_freeze or real) else []
    J = f'{os.path.abspath(A.out_root)}/JOINT'; os.makedirs(f'{J}/occ', exist_ok=True); os.makedirs(f'{vc.RUNS}/logs', exist_ok=True)
    log = open(f'{vc.RUNS}/logs/joint_reference.log', 'a'); steps = {}
    pipe = [f'{EXP}/atrnet_pipeline_v7.py', 'joint', '--root', A.root, '--manifest-dir', A.manifest_dir, '--out-root', A.out_root]
    steps['arrays'] = vd.run_step(pipe + (['--freeze', A.freeze] if A.freeze else []), f'{J}/arrays.npz', tries=3,
                                 timeout=ARRAYS_TIMEOUT, log=log)
    steps['finetune'] = vd.run_step([f'{EXP}/pt_finetune_v7.py', J, '--joint', '--max-epochs', str(A.max_epochs)] + rf, f'{J}/B1ft',
                                    tries=3, timeout=A.ft_timeout, log=log)
    ext = f'{EXP}/extract_features_v7.py'
    for c in C['CEIL_GRID']:
        steps[f'occ_{c}'] = vd.run_step([ext, J, '--train-only', '--ceil', str(c), '--occ-subset', str(A.occ_subset),
                                         '--out', f'{J}/occ/occ_{c}.json'] + rf, f'{J}/occ/occ_{c}.json', timeout=CHIP_TIMEOUT, log=log)
    steps['choose'] = vd.run_step([ext, '--choose', f'{J}/occ'] + rf, f'{J}/occ/clite_choice.json', tries=1, log=log)
    steps['features'] = vd.run_step([ext, J, '--clite', f'{J}/occ/clite_choice.json', '--out', f'{J}/feat/f_clite.npz'] + rf,
                                    f'{J}/feat/f_clite.npz', timeout=CHIP_TIMEOUT, log=log)
    jm = vd.load_manifest(f'{A.manifest_dir}/JOINT.json'); d = np.load(f'{J}/arrays.npz'); fz = np.load(f'{J}/feat/f_clite.npz')
    assert np.array_equal(d['yte'], fz['yte']) and np.array_equal(d['ytr'], fz['ytr'])
    S_head = head_scores(f'{J}/B1ft', d['Xte'])
    S_ncm = cosine_ncm(fz['Ftr'], fz['ytr'], fz['Fte'], C['N_TYPES'])
    yte = d['yte']; allc = list(range(C['N_TYPES']))
    res = dict(kind='joint_reference', files_sha=jm['files_sha'], ceil=json.load(open(f'{J}/occ/clite_choice.json'))['chosen_ceil'],
               n_train_per_class=int(np.bincount(fz['ytr']).min()), trunk_sha256=json.load(open(f'{J}/B1ft/manifest.json'))['trunk_weights_sha256'],
               all40=dict(head=vc.evaluate(S_head, yte, allc, allc, []), ncm_binary=vc.evaluate(S_ncm, yte, allc, allc, [])),
               folds=evaluate_slices(jm, S_head, S_ncm, yte), steps=steps, freeze_sha256=freeze_sha)
    out = f'{J}/joint_reference.json'
    vc.atomic_json(out, res); vc.atomic_npz(f'{J}/joint_scores.npz', head=S_head, ncm_binary=S_ncm, yte=yte)
    vc.write_meta(out, __file__, sys.argv if argv is None else argv, time.time() - t0)
    print(f'joint reference written: {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
