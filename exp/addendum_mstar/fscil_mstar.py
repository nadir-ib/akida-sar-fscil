"""Addendum V7-M learning arms F (AKD1500), F_sw and F_sw_alt (akida software backend) on MSTAR-FSCIL features.
The frozen V7 function exp/fscil_chip_v7.run_rep is called unchanged (arm configuration = fscil_chip_v7.ARMS: NPC 10,
vendor W, augmented shots, acquisition-distinct shots, seeded initial weights, AkidaUnsupervised with exactly the three
V6 arguments, learning competition 0.1); the only changes are made around it:
  * session order: mstar_common.fixed_order() (published order ZIL131, T62, D7, BTR60, T72, ZSU234; 1-way 5-shot each);
  * case: K = 5, mode 'seq' only; R = 10 trials (published T); seed 20470 (V7 streams: shots, init, presentation, base order);
  * test_45: a 10-row placeholder required by run_rep; every test45 entry is removed before anything is written;
  * scores are not saved by run_rep for 'seq'; the analysis recomputes them exactly from the saved per-session weights
    (chip scoring is the host product X@W by V7 D-19, checked against the on-chip forward in every session).
On hardware, every session's on-chip forward of the fixed 1,000-row subset must equal the host potentials and
predict_classes must equal the group-max first index (run_rep raises ChipMismatch otherwise). The chip is opened only in
main() for arm F, under the V7 chip lock (runs_v7/chip.lock). Per-trial checkpoints; nothing prints an accuracy.
Run: python exp/addendum_mstar/fscil_mstar.py FEAT --arm F|F_sw|F_sw_alt --out-dir D [--repeats R] --require-freeze"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import mstar_common as mc
import v7_common as vc
import fscil_chip_v7 as fc


def load(feat):
    Z = dict(np.load(feat)); meta = json.load(open(feat[:-4] + '.json'))
    mc.check_meta(meta)
    Z, _ = mc.with_placeholder(Z)
    return Z, meta


def run_arm(feat, arm, out_dir, R=mc.R_TRIALS, dev=None, stop_after=None, argv=None):
    assert arm in mc.ARMS_M, arm
    cfg = fc.ARMS[arm]
    if cfg['backend'] == 'hw':
        assert dev is not None, 'hardware arm needs the device (main() takes the chip lock first)'
    Z, meta = load(feat); seed = meta['seed']
    chk_idx = vc.chip_check_idx(seed, len(Z['Fte']))
    ck = f'{out_dir}/ckpt'; os.makedirs(ck, exist_ok=True)
    ident = dict(arm=arm, cfg=cfg, R=R, cases=mc.CASES_CHIP, features_sha256=vc.sha256_file(feat),
                 script_sha256=vc.sha256_file(__file__), run_rep_sha256=vc.sha256_file(fc.__file__),
                 common_sha256=vc.sha256_file(mc.__file__))
    idp = f'{ck}/{arm}.inputs.json'
    if os.path.exists(idp):
        if json.load(open(idp)) != json.loads(json.dumps(ident)):
            raise RuntimeError(f'checkpoints in {ck} were made with different inputs; refusing to mix ({idp})')
    else:
        vc.atomic_json(idp, ident)
    t_start = time.perf_counter(); done_new = 0
    for rep in range(R):
        base = f'{ck}/{arm}.r{rep}'
        if all(vc.validate_output(base + s) for s in ('.json', '_w.npz', '_t.json')):
            continue
        with mc.fixed_order():
            rows, weights, scores, timing = fc.run_rep(Z, meta, arm, cfg, rep, mc.CASES_CHIP, dev, chk_idx, ())
        assert not scores
        rows = mc.strip45(rows)
        for r in rows:
            assert r['order'] == mc.NEW_IDS and len(r['sessions']) == mc.NN + 1, r['order']
        vc.atomic_npz(base + '_w.npz', **weights); vc.atomic_json(base + '_t.json', timing); vc.atomic_json(base + '.json', rows)
        print(f'[{arm}] trial {rep + 1}/{R} done', flush=True)
        done_new += 1
        if stop_after is not None and done_new >= stop_after:
            return None
    runs, W_all, T_all = [], {}, []
    for rep in range(R):
        base = f'{ck}/{arm}.r{rep}'
        runs += json.load(open(base + '.json')); T_all += json.load(open(base + '_t.json'))
        W_all.update(dict(np.load(base + '_w.npz')))
    res = dict(arm=arm, protocol=mc.PROTOCOL_TAG, kind='chip_hw' if cfg['backend'] == 'hw' else 'chip_sw',
               config={**cfg, 'R': R, 'cases': '5q fixed published order', 'LC': vc.C['LC'],
                       'W': meta['W_vendor'] if cfg['w'] == 'vendor' else cfg['w'], 'seed': seed,
                       'features': os.path.relpath(os.path.abspath(feat), vc.REPO), 'features_meta_sha': meta.get('sha'),
                       'test_45_note': 'not part of the benchmark; placeholder removed'},
               runs=runs)
    out = f'{out_dir}/{arm}.json'
    vc.atomic_npz(f'{out_dir}/{arm}_weights.npz', **W_all)
    vc.atomic_json(f'{out_dir}/{arm}_timing.json', T_all)
    vc.atomic_json(out, res)
    vc.write_meta(out, __file__, argv or sys.argv, time.perf_counter() - t_start)
    print(f'[{arm}] written {out}', flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('features'); ap.add_argument('--arm', required=True, choices=list(mc.ARMS_M))
    ap.add_argument('--out-dir', required=True); ap.add_argument('--repeats', type=int, default=mc.R_TRIALS)
    ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv)
    if A.require_freeze:
        mc.verify_freeze_m(script=__file__)
    lock = dev = None
    try:
        if fc.ARMS[A.arm]['backend'] == 'hw':
            lock = vc.chip_lock(); dev = vc.chip_device()          # V7 lock and device rule (R10)
        run_arm(A.features, A.arm, A.out_dir, A.repeats, dev, argv=sys.argv if argv is None else argv)
    finally:
        dev = None
        if lock is not None:
            lock.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
