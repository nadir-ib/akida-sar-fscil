"""V8-C fallback F-X, host part 2 (ADDENDUM_V8C.md section 5.2): build the backbone's features from the chip output.
Moves the software-feature results of the backbone (feat/f_clite*.{npz,json}, feat/alias45.json, host/, arms/, the
board_in export, and the board's F outputs pulled to board_out/<bb>/arms and F.rc*) into <backbone>/superseded_sw/ (kept, labelled, never analysed) and writes feat/f_clite_raw.npz with the
chip features (same keys, labels and row order as the software file; Fnp_aug reshaped to (N, 4, dim)) and
feat/f_clite_raw.json (the software extraction meta with sha recomputed, passes ['chip-fx', 2], provenance fields).
Then v8c_run.py prep re-runs the 45-degree slot (backend 'chip (fallback)'), the export (--fx: features only), host
tuning, software arms and host heads on the chip features; the board runs arm F on them (gate: in/<bb>/FX_FEATURES).
Continuous features (host keras, independent of the chip) are kept.
Run: python exp/v8c/v8c_fx_assemble.py RUN_DIR --fx-out BOARD_OUT_DIR [--require-freeze]"""
import os, sys, json, argparse, shutil, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v8c_common as v8


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--fx-out', required=True)
    ap.add_argument('--fx-in', help='the F-X input dir (index.json); default <root>/board_in/<bb>_fx')
    ap.add_argument('--require-freeze', action='store_true')
    A = ap.parse_args(argv); vc = v8.apply()
    if A.require_freeze:
        v8.verify_freeze8(script=__file__)
    rd = os.path.abspath(A.run_dir); bb = os.path.basename(rd); root = os.path.dirname(rd)
    fo = os.path.abspath(A.fx_out); fi = os.path.abspath(A.fx_in or f'{root}/board_in/{bb}_fx')
    res = json.load(open(f'{fo}/fx_result.json')); assert res['complete'] and os.path.exists(f'{fo}/FX_DONE')
    idx = json.load(open(f'{fi}/index.json'))
    Zs = dict(np.load(f'{rd}/feat/f_clite.npz')); meta = json.load(open(f'{rd}/feat/f_clite_raw.json')) \
        if os.path.exists(f'{rd}/feat/f_clite_raw.json') else json.load(open(f'{rd}/feat/f_clite.json'))
    dim = idx['dim']; out = {}
    for key in ('Ftr', 'Fva', 'Fnp', 'Fnp_aug', 'Fte'):
        parts = [np.unpackbits(np.load(f'{fo}/fx/{s["name"]}')['F'], axis=1, count=dim) for s in idx['shards'] if s['key'] == key]
        F = np.concatenate(parts).astype(np.uint8)
        out[key] = F.reshape(idx['shapes'][key]) if key == 'Fnp_aug' else F
        assert out[key].shape == Zs[key].shape, (key, out[key].shape, Zs[key].shape)
    for k in ('ytr', 'tr_az', 'yva', 'va_az', 'ynp', 'pool_az', 'yte'):
        out[k] = Zs[k]
    sup = f'{rd}/superseded_sw'; os.makedirs(sup, exist_ok=True)
    for p in [f'{rd}/feat/{n}' for n in os.listdir(f'{rd}/feat') if n.startswith('f_clite') or n == 'alias45.json'] + \
             [f'{rd}/host', f'{rd}/arms', f'{root}/board_in/{bb}', f'{fo}/arms'] + [f'{fo}/{n}' for n in os.listdir(fo) if n.startswith('F.rc')] + \
             [f'{rd}/{n}' for n in ('DONE', 'DRY_DONE', 'HOST_OK', 'INVALID.json', 'LOGGED', 'bitcheck_result.json')]:
        if os.path.exists(p):
            dst = f'{sup}/board_out_{os.path.basename(p)}' if p.startswith(fo) else f'{sup}/{os.path.basename(p)}'
            shutil.move(p, dst)
    meta = dict(meta, sha={k: vc.sha_array(v) for k, v in out.items()}, passes=['chip-fx', 2], v8c_fx=dict(
        fx_result=res, fx_index_sha256=vc.sha256_file(f'{fi}/index.json'), assembled_utc=time.strftime('%FT%TZ', time.gmtime())),
        occupancy_train=float(out['Ftr'].mean()), W_vendor=vc.vendor_w(out['Ftr']))
    vc.atomic_npz(f'{rd}/feat/f_clite_raw.npz', **out); vc.atomic_json(f'{rd}/feat/f_clite_raw.json', meta)
    vc.atomic_json(f'{rd}/FX_ASSEMBLED', dict(rows_differing_from_software=res['rows_differing_from_software'],
                                             superseded=sup, time=time.strftime('%F %T')))
    print(f'[{bb}] chip features assembled; software results moved to {sup}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
