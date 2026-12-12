"""V7 backbone B1-ft-35 (c1 PLAN §4.4, D-9, D-10/R12; FINAL_PLAN A12). V6 recipe (exp/pt_finetune.py): vendor AkidaNet-0.5
edge model, all layers trainable, Dense(35) head (Dense(40) with --joint), Adam 1e-4, batch 32, <= 100 epochs, early stop on
validation accuracy (patience 10, best weights restored), seed 0, every training image plus 2 circular +-8 px shifted copies,
spike-generator ceiling 1.0 during training, cut at spike_generator/relu afterwards. Validation = the manifest's azimuth-band
validation files (true in V7; the V6 docstring said so wrongly). New-class, pool and test images are never read.
Changes from V6: chunked uint8 prep (1,024 per chunk, preallocated); TF_DETERMINISTIC_OPS=1; per-epoch log (loss, val, seconds),
best epoch, peak RSS, thread counts, trunk SHA, attempt number; save to a temp dir, then rename; the first completed attempt is
final (an existing complete B1ft/ is never overwritten). Prints no accuracy.
A12 pilot: --pilot-out DIR --pilot-arrays FILE (from atrnet_pipeline_v7.py F --base-only; base train/val only) writes ONLY
s/epoch, epochs and peak RSS (plus non-outcome context) to DIR; validation accuracy is used by early stopping in memory only;
the backbone is never saved.
Run: python exp/pt_finetune_v7.py RUN_DIR [--joint] | python exp/pt_finetune_v7.py --pilot-out DIR --pilot-arrays FILE"""
import os, sys, json, time, argparse, shutil, tempfile
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3'); os.environ['TF_DETERMINISTIC_OPS'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v7_common as vc
import v7_data as vd

C = vc.C; FT = C['FT']


def _write(p, text):
    with open(p, 'w') as fh:                                     # REAUDIT m13: closed (flushed) before atomic_write's fsync
        fh.write(text)


assert_backbones_after_freeze = vd.assert_backbones_after_freeze          # moved to v7_data (AUDIT_A B1); kept for importers


def build(NB, seed):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from cnn2snn import load_quantized_model, set_akida_version, AkidaVersion
    keras.utils.set_random_seed(seed)
    with set_akida_version(AkidaVersion.v1):
        q = load_quantized_model(vc.VENDOR_H5)
        for l in q.layers:                              # the vendor file stores only 6 of 38 layers as trainable
            l.trainable = True
        sg = q.get_layer('spike_generator/relu').output
        head = layers.Dense(NB, use_bias=False, name='ft_head')(layers.Flatten()(sg))
        m = keras.Model(q.input, head)
        m.compile(keras.optimizers.Adam(FT['lr']), keras.losses.SparseCategoricalCrossentropy(from_logits=True), ['accuracy'])
    return q, m, keras.Model(q.input, sg)


def train(Xtr, ytr, Xva, yva, NB, max_epochs, pilot=False):
    """Returns (model, trunk, log). log holds per-epoch seconds (+ loss/val in non-pilot mode)."""
    from tensorflow import keras
    Xa, ya = vd.ft_augment(Xtr, ytr, FT['seed'])
    t0 = time.perf_counter(); Xa = vd.prep_uint8(Xa); Xv = vd.prep_uint8(Xva); t_prep = time.perf_counter() - t0
    q, m, trunk = build(NB, FT['seed'])
    rows = []

    class EpochLog(keras.callbacks.Callback):
        def on_epoch_begin(self, e, logs=None):
            self.t = time.perf_counter()

        def on_epoch_end(self, e, logs=None):
            s = time.perf_counter() - self.t
            r = dict(epoch=e + 1, s=round(s, 2))
            if not pilot:
                r.update(loss=float(logs['loss']), val_loss=float(logs['val_loss']), val_accuracy=float(logs['val_accuracy']))
            rows.append(r); print(f'epoch {e + 1} {s:.0f}s', flush=True)

    es = keras.callbacks.EarlyStopping('val_accuracy', patience=FT['patience'], restore_best_weights=True)
    t0 = time.perf_counter()
    m.fit(Xa, ya, batch_size=FT['batch'], validation_data=(Xv, yva), epochs=max_epochs, verbose=0, callbacks=[EpochLog(), es])
    log = dict(epochs=len(rows), s_per_epoch=[r['s'] for r in rows], t_finetune_s=round(time.perf_counter() - t0, 1),
               t_prep_s=round(t_prep, 1), n_train_aug=int(len(Xa)), n_val=int(len(Xv)), best_epoch=int(es.best_epoch) + 1,
               history=rows)
    return m, trunk, log


def pilot(A):
    out = os.path.abspath(A.pilot_out)
    assert not out.startswith(os.path.abspath(vc.RUNS) + os.sep), 'A12: pilot output must not be under runs_v7'
    arr = dict(np.load(A.pilot_arrays))
    assert set(arr) == {'Xtr', 'ytr', 'tr_az', 'Xva', 'yva', 'va_az'}, f'pilot arrays must be base-only: {sorted(arr)}'
    meta_f = A.pilot_arrays[:-4] + '.meta.json'
    m_ = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
    m, trunk, log = train(arr['Xtr'], arr['ytr'], arr['Xva'], arr['yva'], C['N_BASE'], A.max_epochs, pilot=True)
    del m, trunk                                                 # the pilot backbone is never saved
    res = dict(s_per_epoch=log['s_per_epoch'], epochs=log['epochs'], peak_rss_GB=round(vd.peak_rss_gb(), 2),
               context=dict(arrays_sha256=vc.sha256_file(A.pilot_arrays), fold=m_.get('fold'), max_epochs=A.max_epochs,
                            n_train_aug=log['n_train_aug'], n_val=log['n_val'], t_prep_s=log['t_prep_s'],
                            threads=vd.threads(), loadavg=os.getloadavg()))
    vc.atomic_json(f'{out}/pilot_finetune_f{m_.get("fold")}.json', res)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir', nargs='?'); ap.add_argument('--joint', action='store_true')
    ap.add_argument('--max-epochs', type=int, default=FT['max_epochs'])
    ap.add_argument('--pilot-out'); ap.add_argument('--pilot-arrays'); ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv); t_wall = time.time()
    freeze_sha = vd.require_freeze(A.require_freeze, __file__)
    if A.pilot_out:
        assert A.pilot_arrays and not A.run_dir and not A.joint and not A.require_freeze
        return pilot(A)
    rd = os.path.abspath(A.run_dir); out = f'{rd}/B1ft'
    if vc.validate_output(out):
        if not os.path.exists(f'{rd}/PREP_OK'):                     # killed between rename and PREP_OK (AUDIT_A M2)
            sha = json.load(open(f'{out}/manifest.json'))['trunk_weights_sha256']
            vc.atomic_write(f'{rd}/PREP_OK', lambda p: _write(p, sha + '\n'))
        print(f'{out} complete: the first completed fine-tune is final (R12); not re-run', flush=True); return 0
    attempts_f = f'{rd}/B1ft.attempts.json'
    att = json.load(open(attempts_f)) if os.path.exists(attempts_f) else dict(attempts=0, log=[])
    att['attempts'] += 1; att['log'].append(dict(attempt=att['attempts'], start=time.strftime('%Y-%m-%dT%H:%M:%S')))
    vc.atomic_json(attempts_f, att)
    d = np.load(f'{rd}/arrays.npz')
    Xtr, ytr, Xva, yva = d['Xtr'], d['ytr'], d['Xva'], d['yva']
    NB = C['N_TYPES'] if A.joint else C['N_BASE']
    assert int(ytr.max()) + 1 == NB and sorted(set(ytr.tolist())) == list(range(NB)) and set(yva.tolist()) <= set(range(NB))
    m, trunk, log = train(Xtr, ytr, Xva, yva, NB, A.max_epochs)
    tmp = tempfile.mkdtemp(dir=rd, prefix='.tmp_B1ft_')
    try:
        trunk.save(f'{tmp}/model_quant_trunk.h5')
        if A.joint:
            np.save(f'{tmp}/head.npy', m.get_layer('ft_head').get_weights()[0])
        man = dict(backbone='B1-ft-40-joint' if A.joint else 'B1-ft-35', run=os.path.basename(rd), n_base=NB,
                   max_epochs=A.max_epochs, lr=FT['lr'], batch=FT['batch'], patience=FT['patience'], seed=FT['seed'],
                   ft_shift_copies=C['FT_SHIFT_COPIES'], trainable_weights=len(m.trainable_weights), attempt=att['attempts'],
                   trunk_weights_sha256=vd.weights_sha(trunk), trunk_file_sha256=vc.sha256_file(f'{tmp}/model_quant_trunk.h5'),
                   arrays_sha256=vc.sha256_file(f'{rd}/arrays.npz'), peak_rss_GB=round(vd.peak_rss_gb(), 2),
                   threads=vd.threads(), loadavg=os.getloadavg(), **log)
        man['freeze_sha256'] = freeze_sha                     # REAUDIT MAJOR-2: provenance inside the backbone itself
        vc.atomic_json(f'{tmp}/manifest.json', man)
        os.rename(tmp, out); vd.fsync_dir(rd)
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
    att['log'][-1].update(end=time.strftime('%Y-%m-%dT%H:%M:%S'), completed=True); vc.atomic_json(attempts_f, att)
    vc.atomic_write(f'{rd}/PREP_OK', lambda p: _write(p, man['trunk_weights_sha256'] + '\n'))
    vc.write_meta(f'{out}/manifest.json', __file__, sys.argv if argv is None else argv, time.time() - t_wall,
                  extra=dict(freeze_sha256=freeze_sha))
    print(f'[{os.path.basename(rd)}] B1ft saved: {log["epochs"]} epochs', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
