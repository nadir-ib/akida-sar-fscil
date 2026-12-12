"""V7 continuous reference features (c1 PLAN §4.6; F8). Host keras forward (CPU) of the B1-ft trunk to the INPUT of
spike_generator/relu, i.e. before the 1-bit quantiser; same prep and the same new-pool copies (stream 'copies') as
extract_features_v7.py. No chip. Output <out> (feat/c_cont.npz): Ctr Cva Cnp Cnp_aug Cte Cte45 (those whose images exist), float16.
Keras quantiser rule (cnn2snn QuantizedReLU, 1 bit): bit = x > ceil/2; F8 measures agreement with the chip bits.
Run: python exp/extract_continuous_v7.py RUN_DIR [--model DIR] --out feat/c_cont.npz"""
import os, sys, json, argparse, time
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_common as vc
import v7_data as vd

C = vc.C
FEAT = [('Xtr', 'Ctr'), ('Xva', 'Cva'), ('Xnp', 'Cnp'), ('Xte', 'Cte'), ('Xte45', 'Cte45')]


def cont_model(model_dir):
    from tensorflow import keras
    q, L, _ = vd.load_trunk(model_dir)
    return keras.Model(q.input, L.input)


def forward(M, X, chunk=256):
    """float32 pre-quantiser activations, flattened (N, D)."""
    return np.concatenate([M.predict(vd.prep_uint8(X[i:i + chunk]), verbose=0, batch_size=64).reshape(len(X[i:i + chunk]), -1)
                           for i in range(0, len(X), chunk)]).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir'); ap.add_argument('--model'); ap.add_argument('--out', required=True)
    ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv); t0 = time.time()
    freeze_sha = vd.require_freeze(A.require_freeze, __file__)
    rd = os.path.abspath(A.run_dir); model = os.path.abspath(A.model or f'{rd}/B1ft')
    meta_a = json.load(open(f'{rd}/arrays.meta.json')); seed = int(meta_a['seed'])
    d = np.load(f'{rd}/arrays.npz'); M = cont_model(model); out = {}
    for kx, kc in FEAT:
        if kx in d.files:
            out[kc] = forward(M, d[kx]).astype(np.float16)
    if 'Xnp' in d.files:
        Xn = d['Xnp']
        out['Cnp_aug'] = forward(M, vd.np_copies(Xn, seed).reshape(-1, *Xn.shape[1:])).astype(np.float16).reshape(len(Xn), C['N_COPIES'], -1)
    vc.atomic_npz(A.out, **out)
    vc.write_meta(A.out, __file__, sys.argv if argv is None else argv, time.time() - t0,
                  extra=dict(fold=meta_a.get('fold'), seed=seed, model=model, model_sha256=vc.sha256_file(f'{model}/model_quant_trunk.h5'),
                             dim=int(out['Ctr'].shape[1]), sha={k: vc.sha_array(v) for k, v in out.items()},
                             layer='input of spike_generator/relu', dtype='float16', freeze_sha256=freeze_sha))
    print(f'continuous features written: {A.out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
