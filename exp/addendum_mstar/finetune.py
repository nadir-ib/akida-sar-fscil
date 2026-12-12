"""Addendum V7-M backbone (B1-ft-4): the frozen V7 recipe exp/pt_finetune_v7.train() (imported, unchanged) with a
Dense(4) head on the four base classes: vendor AkidaNet-0.5 edge model, all layers trainable, Adam 1e-4, batch 32,
<= 100 epochs, early stop on base-band validation accuracy (patience 10, best weights restored), seed 0, each training
image plus 2 circular +-8 px copies, bilinear 128 -> 224 uint8, cut at spike_generator/relu. Reads only Xtr/ytr/Xva/yva
of RUN/arrays.npz (17 deg base files). The first completed attempt is final (V7 D-10); attempts are logged; the saved
manifest carries the addendum freeze SHA-256. Prints no accuracy.
Run: python exp/addendum_mstar/finetune.py --require-freeze [--run-dir D] [--max-epochs N]"""
import os, sys, json, time, argparse, shutil, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import pt_finetune_v7 as ptf             # sets the V7 TF environment (legacy keras, CPU, deterministic ops) before TF loads
import numpy as np
import mstar_common as mc
import v7_common as vc
import v7_data as vd

FT = vc.C['FT']


def _write(p, text):
    with open(p, 'w') as fh:
        fh.write(text)


def finetune(rd, max_epochs=FT['max_epochs'], freeze_sha=None, train_fn=None):
    rd = os.path.abspath(rd); out = f'{rd}/B1ft'
    if vc.validate_output(out):
        print(f'{out} complete: the first completed fine-tune is final; not re-run', flush=True); return out, False
    attempts_f = f'{rd}/B1ft.attempts.json'
    att = json.load(open(attempts_f)) if os.path.exists(attempts_f) else dict(attempts=0, log=[])
    att['attempts'] += 1; att['log'].append(dict(attempt=att['attempts'], start=time.strftime('%Y-%m-%dT%H:%M:%S')))
    vc.atomic_json(attempts_f, att)
    d = np.load(f'{rd}/arrays.npz')
    Xtr, ytr, Xva, yva = d['Xtr'], d['ytr'], d['Xva'], d['yva']
    assert sorted(set(ytr.tolist())) == list(range(mc.NB)) and set(yva.tolist()) <= set(range(mc.NB))
    m, trunk, log = (train_fn or ptf.train)(Xtr, ytr, Xva, yva, mc.NB, max_epochs)
    tmp = tempfile.mkdtemp(dir=rd, prefix='.tmp_B1ft_')
    try:
        trunk.save(f'{tmp}/model_quant_trunk.h5')
        man = dict(backbone='B1-ft-4 (MSTAR-FSCIL base)', protocol=mc.PROTOCOL_TAG, n_base=mc.NB, max_epochs=max_epochs,
                   lr=FT['lr'], batch=FT['batch'], patience=FT['patience'], seed=FT['seed'],
                   ft_shift_copies=vc.C['FT_SHIFT_COPIES'], trainable_weights=len(m.trainable_weights), attempt=att['attempts'],
                   trunk_weights_sha256=vd.weights_sha(trunk), trunk_file_sha256=vc.sha256_file(f'{tmp}/model_quant_trunk.h5'),
                   arrays_sha256=vc.sha256_file(f'{rd}/arrays.npz'), peak_rss_GB=round(vd.peak_rss_gb(), 2),
                   threads=vd.threads(), loadavg=os.getloadavg(), recipe='exp/pt_finetune_v7.train (unchanged)', **log)
        man['freeze_sha256'] = freeze_sha
        vc.atomic_json(f'{tmp}/manifest.json', man)
        os.rename(tmp, out); vd.fsync_dir(rd)
    finally:
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
    att['log'][-1].update(end=time.strftime('%Y-%m-%dT%H:%M:%S'), completed=True); vc.atomic_json(attempts_f, att)
    vc.atomic_write(f'{rd}/PREP_OK', lambda p: _write(p, man['trunk_weights_sha256'] + '\n'))
    return out, True


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--run-dir', default=mc.RUN)
    ap.add_argument('--max-epochs', type=int, default=FT['max_epochs']); ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv); t0 = time.time()
    freeze_sha = None
    if A.require_freeze:
        mc.verify_freeze_m(script=__file__); freeze_sha = mc.freeze_sha_m()
    out, new = finetune(A.run_dir, A.max_epochs, freeze_sha)
    if A.require_freeze:
        mc.backbone_after_freeze(A.run_dir)
    if new:
        vc.write_meta(f'{out}/manifest.json', __file__, sys.argv if argv is None else argv, time.time() - t0,
                      extra=dict(addendum_freeze_sha256=freeze_sha))
    print(f'B1ft ready: {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
