"""V8-C bit-identity check on the AKD1500 (board; akida + numpy only). ADDENDUM_V8C.md section 5, rule B.
Maps <dir>/trunk.fbz on the device (hw_only, passes must be [2] as in V7), forwards bitcheck.npz X in chunks of 128 and
compares every output bit with bitcheck.npz F (the software-backend features of the same rows).
PASS = every bit of every row equal. Writes <dir>/bitcheck_result.json; exit 0 on PASS, 4 on FAIL, 75 if no device.
--software (tests only): run the same comparison without mapping (exercises the code on any host).
Run (board, under ~/akida_lock.sh): python v8c_board_bitcheck.py DIR [--software]"""
import os, sys, json, time, platform
import numpy as np


def main():
    d = sys.argv[1]; sw = '--software' in sys.argv
    import akida
    z = np.load(f'{d}/bitcheck.npz'); X, F, src = z['X'], z['F'], z['src']
    m = akida.Model(f'{d}/trunk.fbz')
    dev = None
    if not sw:
        t_wait = time.monotonic()
        while not akida.devices():
            if time.monotonic() - t_wait > 600:
                print('no akida device available', file=sys.stderr); sys.exit(75)
            time.sleep(5)
        dev = akida.devices()[0]
        m.map(dev, hw_only=True)
        passes = [len(s.passes) for s in m.sequences]
        assert passes == [2], f'unexpected mapping {passes}'
    else:
        passes = ['sw']
    t0 = time.perf_counter()
    Z = np.concatenate([m.forward(X[i:i + 128]) for i in range(0, len(X), 128)]).reshape(len(X), -1).astype(np.uint8)
    t = time.perf_counter() - t0
    diff_rows = (Z != F).any(1)
    kinds = np.array([s.split(':')[0] for s in src])
    res = dict(dir=os.path.abspath(d), backend='software (test mode)' if sw else 'AKD1500 hw_only', device=str(dev) if dev else None,
               passes=passes, n_rows=int(len(F)), n_rows_differing=int(diff_rows.sum()), n_bits_differing=int((Z != F).sum()),
               rows_differing_by_source={k: int(diff_rows[kinds == k].sum()) for k in sorted(set(kinds))},
               first_differing=[str(s) for s in src[diff_rows][:20]], ms_per_img=round(1000 * t / len(X), 2),
               PASS=bool(not diff_rows.any()), akida=akida.__version__, host=platform.platform(), time_utc=time.strftime('%FT%TZ', time.gmtime()))
    tmp = f'{d}/.bitcheck_result.json'
    json.dump(res, open(tmp, 'w'), indent=1); os.replace(tmp, f'{d}/bitcheck_result.json')
    print(f"bitcheck {'PASS' if res['PASS'] else 'FAIL'}: {res['n_rows_differing']} of {res['n_rows']} rows differ", flush=True)
    m = None
    sys.exit(0 if res['PASS'] else 4)


if __name__ == '__main__':
    main()
