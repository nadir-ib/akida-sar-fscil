"""V8-C fallback F-X, board part (akida + numpy only). ADDENDUM_V8C.md section 5.2.
Maps <in>/trunk.fbz on the AKD1500 (hw_only, passes [2] as V7) and forwards every shard X_*.npz in chunks of 128; writes
<out>/fx/<shard> (packed features) per shard, so an interrupted job resumes at the next missing shard. At the end it
counts, per key, the rows that differ from the software features (fsw.npz) and writes <out>/fx_result.json and <out>/FX_DONE.
--software (tests only): same without mapping.
Run (board, under ~/akida_lock.sh): python v8c_board_extract.py IN_DIR OUT_DIR [--software]"""
import os, sys, json, time, platform
import numpy as np


def main():
    ind, outd = sys.argv[1], sys.argv[2]; sw = '--software' in sys.argv
    import akida
    idx = json.load(open(f'{ind}/index.json')); os.makedirs(f'{outd}/fx', exist_ok=True)
    m = akida.Model(f'{ind}/trunk.fbz'); dev = None
    if not sw:
        t_wait = time.monotonic()
        while not akida.devices():
            if time.monotonic() - t_wait > 600:
                print('no akida device available', file=sys.stderr); sys.exit(75)
            time.sleep(5)
        dev = akida.devices()[0]; m.map(dev, hw_only=True)
        passes = [len(s.passes) for s in m.sequences]; assert passes == [2], f'unexpected mapping {passes}'
    else:
        passes = ['sw']
    t_tot, n_tot = 0.0, 0
    for s in idx['shards']:
        p = f'{outd}/fx/{s["name"]}'
        if os.path.exists(p):
            continue
        X = np.load(f'{ind}/{s["name"]}')['X']; assert len(X) == s['stop'] - s['start']
        t0 = time.perf_counter()
        Z = np.concatenate([m.forward(X[i:i + 128]) for i in range(0, len(X), 128)]).reshape(len(X), -1).astype(np.uint8)
        t_tot += time.perf_counter() - t0; n_tot += len(X)
        assert Z.shape[1] == idx['dim'] and set(np.unique(Z).tolist()) <= {0, 1}
        tmp = f'{outd}/fx/.tmp_{s["name"]}'
        np.savez_compressed(tmp, F=np.packbits(Z.astype(bool), axis=1), n=np.array(len(Z)))
        os.replace(tmp, p); print(f'{s["name"]} {len(X)} rows', flush=True)
    fsw = np.load(f'{ind}/fsw.npz'); diff = {}
    for key in fsw.files:
        parts = [np.load(f'{outd}/fx/{s["name"]}')['F'] for s in idx['shards'] if s['key'] == key]
        Fc = np.concatenate(parts); diff[key] = int((Fc != fsw[key]).any(1).sum())
        assert len(Fc) == len(fsw[key]), key
    res = dict(backend='software (test mode)' if sw else 'AKD1500 hw_only', device=str(dev) if dev else None, passes=passes,
               n_rows=int(sum(s['stop'] - s['start'] for s in idx['shards'])), rows_differing_from_software=diff,
               ms_per_img_this_attempt=round(1000 * t_tot / n_tot, 2) if n_tot else None, complete=True,
               akida=akida.__version__, host=platform.platform(), time_utc=time.strftime('%FT%TZ', time.gmtime()))
    json.dump(res, open(f'{outd}/.fx_result.json', 'w'), indent=1); os.replace(f'{outd}/.fx_result.json', f'{outd}/fx_result.json')
    open(f'{outd}/FX_DONE', 'w').write(res['time_utc'] + '\n')
    print(f'F-X extraction complete: {res["n_rows"]} rows; differing from software: {diff}', flush=True)


if __name__ == '__main__':
    main()
