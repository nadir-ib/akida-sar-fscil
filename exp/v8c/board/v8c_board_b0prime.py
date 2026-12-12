"""V8-C check B0' on the board (akida + numpy only; VERIFY_prefreeze M-3). Same run as V7-R2 (exp/addendum_energy/r2_run.py):
the unchanged fscil_chip_v7.py, arm F, repeats 0-2, default cases, on V7 fold 0 features; v7_common.RUNS/REPO point at the
board lock directory (the only change, as in r2_run.py). Then every array of the replay is compared with the V7 reference.
PASS = identical key sets and every array byte-identical (dtype, shape, bytes). Writes OUT/b0prime_result.json and, on
PASS only, OUT/PASS. Exit 0 on PASS, 4 on FAIL.
--test-sw (tests only, any host): arm F_sw against the V7 F_sw reference (package from v8c_b0prime_export.py --test-sw).
Run (board, under ~/akida_lock.sh): python v8c_board_b0prime.py IN_DIR OUT_DIR LOCK_DIR [--test-sw]"""
import os, sys, json, time, platform
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))):
    sys.path.insert(0, p)
import numpy as np


def main():
    ind, outd, lockd = (os.path.abspath(a) for a in sys.argv[1:4]); test = '--test-sw' in sys.argv
    import v7_common as vc
    vc.REPO = os.path.dirname(lockd); vc.RUNS = lockd
    import fscil_chip_v7 as fsc
    arm = 'F_sw' if test else 'F'
    run = f'{outd}/run'; os.makedirs(run, exist_ok=True)
    rc = fsc.main([f'{ind}/f_clite.npz', '--arm', arm, '--repeats', '3', '--out-dir', run])
    res = dict(check="B0': V7-R2 replay", arm=arm, test_sw=test, rc=rc, compared={}, host=platform.platform(),
               time_utc=time.strftime('%FT%TZ', time.gmtime()))
    ok = rc == 0
    for kind in ('weights', 'scores'):
        ref = np.load(f'{ind}/ref_F_{kind}.npz'); got = np.load(f'{run}/{arm}_{kind}.npz')
        same_keys = set(ref.files) == set(got.files)
        n_eq = sum(1 for k in ref.files if k in got.files and ref[k].dtype == got[k].dtype and ref[k].shape == got[k].shape
                   and ref[k].tobytes() == got[k].tobytes())
        res['compared'][kind] = dict(n_ref=len(ref.files), n_got=len(got.files), same_keys=same_keys, n_identical=n_eq)
        ok = ok and same_keys and n_eq == len(ref.files)
    res['PASS'] = bool(ok)
    json.dump(res, open(f'{outd}/.b0prime_result.json', 'w'), indent=1); os.replace(f'{outd}/.b0prime_result.json', f'{outd}/b0prime_result.json')
    if ok:
        open(f'{outd}/PASS', 'w').write(res['time_utc'] + '\n')
    print(f"B0' {'PASS' if ok else 'FAIL'}: {res['compared']}", flush=True)
    sys.exit(0 if ok else 4)


if __name__ == '__main__':
    main()
