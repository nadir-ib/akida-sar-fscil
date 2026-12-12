"""Addendum V7-M determinism replay of arm F (V7-R1 rule). The replay is made by
  fscil_mstar.py FEAT --arm F --repeats 3 --out-dir RUN/replay --require-freeze
(same features, same streams; trials 0-2 must reproduce trials 0-2 of RUN/arms). PASS = for every key of the replay's
F_weights.npz (packed weights and threshold_learning after every session) the array is byte-identical (dtype, shape,
bytes) to the same key in RUN/arms/F_weights.npz, and every replay row's final_weight_sha and shots equal the original's.
A mismatch is reported with key and count of differing elements; the replay is never repeated to obtain a pass.
Writes RUN/replay/replay_result.json and a copy to the evidence folder. Never opens the chip.
Run: python exp/addendum_mstar/replay_check.py [--run-dir D] [--evidence F]"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import mstar_common as mc
import v7_common as vc


def compare(orig_dir, rep_dir, arm='F'):
    zo = np.load(f'{orig_dir}/{arm}_weights.npz'); zr = np.load(f'{rep_dir}/{arm}_weights.npz')
    mism = []
    for k in sorted(zr.files):
        a, b = zr[k], (zo[k] if k in zo.files else None)
        if b is None:
            mism.append(dict(key=k, reason='missing in original')); continue
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            n = int((a != b).sum()) if a.shape == b.shape else None
            mism.append(dict(key=k, reason='bytes differ', n_diff=n))
    ro = {r['rep']: r for r in json.load(open(f'{orig_dir}/{arm}.json'))['runs']}
    rows = json.load(open(f'{rep_dir}/{arm}.json'))['runs']
    for r in rows:
        o = ro.get(r['rep'])
        if o is None or o['final_weight_sha'] != r['final_weight_sha'] or o['shots'] != r['shots'] or o['init_sha'] != r['init_sha']:
            mism.append(dict(key=f"row r{r['rep']}", reason='final_weight_sha / shots / init differ'))
    return dict(arm=arm, verdict='PASS' if not mism and zr.files else 'FAIL', n_keys=len(zr.files),
                reps=sorted(r['rep'] for r in rows), mismatches=mism,
                original_sha256=vc.sha256_file(f'{orig_dir}/{arm}_weights.npz'),
                replay_sha256=vc.sha256_file(f'{rep_dir}/{arm}_weights.npz'))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--run-dir', default=mc.RUN)
    ap.add_argument('--evidence', default=f'{mc.EVID}/replay_result.json')
    A = ap.parse_args(argv)
    res = compare(f'{A.run_dir}/arms', f'{A.run_dir}/replay')
    res['protocol'] = mc.PROTOCOL_TAG
    vc.atomic_json(f'{A.run_dir}/replay/replay_result.json', res); vc.atomic_json(A.evidence, res)
    print(f"replay: {res['verdict']} ({res['n_keys']} keys, {len(res['mismatches'])} mismatches)", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
