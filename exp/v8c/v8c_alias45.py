"""V8-C schema shim (ADDENDUM_V8C.md section 5): the frozen V7 step scripts (fscil_chip_v7.py, host_baselines_v7.py) read a
45-degree test set (Fte45/yte45, Cte45) that V8-C does not have. This step writes feat/f_clite.npz = f_clite_raw.npz plus
Fte45 := Fte, yte45 := yte, and feat/c_cont.npz = c_cont_raw.npz plus Cte45 := Cte. The copy is scored by those scripts
and never read by the V8-C analysis. The feature meta (f_clite.json) is the extraction meta with the sha entries of the
two copies added and the V8-C provenance fields (backend, raw-file SHA-256).
Run: python exp/v8c/v8c_alias45.py RUN_DIR [--dry]"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v8c_common as v8
import v7_common as vc


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--require-freeze', action='store_true')
    ap.add_argument('--backend', default='software')
    A = ap.parse_args(argv); v8.apply()
    if A.require_freeze:
        v8.verify_freeze8(script=__file__)
    fd = f'{os.path.abspath(A.run_dir)}/feat'
    raw, craw = f'{fd}/f_clite_raw.npz', f'{fd}/c_cont_raw.npz'
    Z = dict(np.load(raw)); meta = json.load(open(raw[:-4] + '.json'))
    assert 'Fte45' not in Z and 'yte45' not in Z, 'raw features already carry a 45-degree set'
    Z['Fte45'] = Z['Fte'].copy(); Z['yte45'] = Z['yte'].copy()
    meta['sha'] = dict(meta['sha'], Fte45=vc.sha_array(Z['Fte45']), yte45=vc.sha_array(Z['yte45']))
    meta.update(v8c_backend=A.backend, v8c_raw_sha256=vc.sha256_file(raw), v8c_test45_slot='copy of Fte (schema only; not analysed)')
    vc.atomic_npz(f'{fd}/f_clite.npz', **Z); vc.atomic_json(f'{fd}/f_clite.json', meta)
    Zc = dict(np.load(craw)); assert 'Cte45' not in Zc
    Zc['Cte45'] = Zc['Cte'].copy()
    vc.atomic_npz(f'{fd}/c_cont.npz', **Zc)
    vc.atomic_json(f'{fd}/alias45.json', dict(f_clite_raw_sha256=meta['v8c_raw_sha256'], c_cont_raw_sha256=vc.sha256_file(craw),
                                             f_clite_sha256=vc.sha256_file(f'{fd}/f_clite.npz'), c_cont_sha256=vc.sha256_file(f'{fd}/c_cont.npz')))
    print(f'45-degree schema slot filled (copy of the test set): {fd}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
