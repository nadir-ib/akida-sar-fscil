"""V8-C learning-layer arms: the unchanged exp/fscil_chip_v7.py run in this process with V8-C settings (host and board).
* Registered V7 arms (F, F_sw, F1_sw) run exactly as in V7 (same ARMS entries, streams, readouts, checks, D-19 on-chip
  check on 1,000 test rows per session, predict_classes check), with cases 5s,10s (config) and 30 repeats.
* F_sep_sw (ADDENDUM_V8C.md section 7.4; software only, F_sep on the chip is refused): registered into
  fscil_chip_v7.ARMS with the configuration selected for this backbone by v8c_fsep.py select (fsep/select.json);
  fscil_chip_v7.build is wrapped for this arm only, to construct AkidaUnsupervised with the selected parameters
  (learning competition, plasticity triple; NPC and W through the ARMS entry). The per-row 'optimizer' field written by fscil_chip_v7 records the stored parameters.
* Board use (no TF, no repo): v7_common.RUNS/REPO are pointed at --lock-dir (the in-script chip lock), as r2_run.py did.
* --dry (tests only): D-19 subset size 100 for the tiny pseudo-test set.
* --dry-hw-as-sw (tests only, output path must contain /dry): arm F is run in the software backend to exercise the
  analysis path; the output says so (kind chip_sw, config.backend sw).
Run: python v8c_arms.py FEAT --arm A --out-dir D [--lock-dir L] [--fold f] [--require-freeze] [--dry-hw-as-sw] [--repeats R]"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v7_common as vc
import fscil_chip_v7 as fsc

CFG = json.load(open(os.path.join(HERE, 'v8c_config.json')))


def fsep_params(fold, features):
    s = CFG['F_sep']
    if s['status'] != 'specified':
        raise SystemExit(f"F_sep is {s['status']}: fill v8c_config.json F_sep before the freeze (ADDENDUM_V8C.md H7)")
    if s['mode'] == 'fixed':
        p = s['fixed']
    elif s['mode'] == 'per_fold':
        p = s['fixed'][str(fold)]
    else:                                              # 'reselect': v8c_fsep.py select on this backbone's base data
        sel = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(features))), 'fsep', 'select.json')
        p = json.load(open(sel))['chosen']
    assert set(p) == set(s['keys']), p
    return p


def register_fsep(fold, W_vendor, features):
    p = fsep_params(fold, features)
    W = int(W_vendor) if float(p['wf']) == 1.0 else int(round(float(p['wf']) * W_vendor))   # = rule_core.W_of
    for name, backend in (('F_sep', 'hw'), ('F_sep_sw', 'sw')):
        fsc.ARMS[name] = dict(backend=backend, npc=int(p['npc']), w=W, aug=True, alt=False, eps=False,
                              R=vc.C['R_PRIMARY'], shot_mode='acq', opt=dict(lc=float(p['lc']), ip=float(p['ip']),
                                                                            mp=float(p['mp']), pd=float(p['pd'])))
    orig = fsc.build

    def build(backend, DIM, U, W_, NC, w0, eps, dev=None, _opt=None):
        if _opt is None:
            return orig(backend, DIM, U, W_, NC, w0, eps, dev)
        import akida
        from akida import InputData, FullyConnected, AkidaUnsupervised
        m = akida.Model()
        m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
        m.add(FullyConnected(units=U, activation=False, name='edge'))
        kw = {k: v for k, v, d in (('initial_plasticity', _opt['ip'], 1.0), ('min_plasticity', _opt['mp'], 0.1),
                                   ('plasticity_decay', _opt['pd'], 0.25)) if v != d}
        opt = AkidaUnsupervised(num_weights=W_, num_classes=NC, learning_competition=_opt['lc'], **kw)
        m.compile(optimizer=opt); m.layers[-1].set_variable('weights', w0)
        if backend == 'hw':
            m.map(dev, hw_only=True); assert len(m.sequences) == 1 and len(m.sequences[0].passes) == 1
        else:
            assert m.device is None
        assert np.array_equal(np.asarray(m.layers[-1].get_variable('weights')), w0)
        return m, {k: float(getattr(opt, k)) for k in ('initial_plasticity', 'min_plasticity', 'plasticity_decay', 'learning_competition')}
    return build


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('features'); ap.add_argument('--arm', required=True); ap.add_argument('--out-dir', required=True)
    ap.add_argument('--lock-dir'); ap.add_argument('--require-freeze', action='store_true')
    ap.add_argument('--dry-hw-as-sw', action='store_true'); ap.add_argument('--dry', action='store_true'); ap.add_argument('--repeats'); ap.add_argument('--cases', default=CFG['cases'])
    A, rest = ap.parse_known_args(argv)
    if A.require_freeze:                               # host: the full V8-C settings and freeze
        import v8c_common as v8
        v8.apply(); v8.verify_freeze8(script=__file__)
    if A.lock_dir:
        vc.REPO = os.path.abspath(os.path.dirname(A.lock_dir.rstrip('/'))); vc.RUNS = os.path.abspath(A.lock_dir)
    meta = json.load(open(A.features[:-4] + '.json'))
    if A.arm in ('F_sep', 'F_sep_sw'):
        if A.arm == 'F_sep' and not CFG['F_sep'].get('chip', True):
            raise SystemExit('F_sep is software-only in V8-C (config F_sep.chip = false)')
        wrapped = register_fsep(meta['fold'], meta['W_vendor'], A.features)
        cfg = fsc.ARMS[A.arm]
        fsc.build = lambda backend, DIM, U, W, NC, w0, eps, dev=None: wrapped(backend, DIM, U, W, NC, w0, eps, dev, _opt=cfg['opt'])
    if A.dry or A.dry_hw_as_sw:                         # tiny pseudo-test set: D-19 subset of 100 rows (tests only)
        assert '/dry' in os.path.abspath(A.out_dir), '--dry only for dry outputs'
        vc.C['N_CHIP_CHECK'] = 100
    if A.dry_hw_as_sw:
        assert '/dry' in os.path.abspath(A.out_dir), '--dry-hw-as-sw only for dry outputs'
        fsc.ARMS[A.arm] = dict(fsc.ARMS[A.arm], backend='sw')
    fwd = [A.features, '--arm', A.arm, '--out-dir', A.out_dir, '--cases', A.cases] + (['--repeats', A.repeats] if A.repeats else []) \
        + (['--require-freeze'] if A.require_freeze else []) + rest
    return fsc.main(fwd)


if __name__ == '__main__':
    sys.exit(main())
