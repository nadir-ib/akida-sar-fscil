"""V8-C check B0' (ADDENDUM_V8C.md section 5.5; VERIFY_prefreeze M-3), host part: the V7-R2 replay package.
B0' repeats, on the board and before any V8-C chip job, the V7-R2 replay (ADDENDUM_V7_postmove.md / R2_RESULT.md): the
unchanged fscil_chip_v7.py, V7 fold 0, arm F, repeats 0-2, default cases, on the saved V7 features. PASS = every replayed
weight array and score array byte-identical to the V7 run (runs_v7/EOC_f0/arms/F_weights.npz, F_scores.npz).
Writes <out>/B0prime/: f_clite.npz + f_clite.json (V7 fold 0 features, SHA checked against the V7 GATE_LOG hash list),
ref_F_weights.npz and ref_F_scores.npz (the V7 arrays of repeats 0-2), SHA256SUMS, READY.
--test-sw (tests only): reference = V7 F_sw arrays (software replay; checks the comparison code on the host).
Run: python exp/v8c/v8c_b0prime_export.py --out runs_v8c/board_in [--test-sw]"""
import os, sys, json, argparse, shutil, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v7_common as vc

V7 = f'{vc.REPO}/runs_v7/EOC_f0'
HASHES = f'{vc.REPO}/docs/paper/evidence/chip_move/V7_RESULT_HASHES_from_GATE_LOG.sha256'


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--test-sw', action='store_true')
    A = ap.parse_args(argv)
    arm = 'F_sw' if A.test_sw else 'F'
    od = f'{os.path.abspath(A.out)}/B0prime' + ('_testsw' if A.test_sw else ''); os.makedirs(od, exist_ok=True)
    listed = {l.split(None, 1)[1].strip(): l.split()[0] for l in open(HASHES) if l.strip() and not l.startswith('#')}
    for rel in ('runs_v7/EOC_f0/feat/f_clite.npz', f'runs_v7/EOC_f0/arms/{arm}_weights.npz', f'runs_v7/EOC_f0/arms/{arm}_scores.npz'):
        assert listed.get(rel) == vc.sha256_file(f'{vc.REPO}/{rel}'), f'V7 file differs from its GATE_LOG hash: {rel}'
    shutil.copy2(f'{V7}/feat/f_clite.npz', f'{od}/f_clite.npz'); shutil.copy2(f'{V7}/feat/f_clite.json', f'{od}/f_clite.json')
    for kind in ('weights', 'scores'):
        z = np.load(f'{V7}/arms/{arm}_{kind}.npz')
        keep = {k: z[k] for k in z.files if k.split('_')[0] in ('r0', 'r1', 'r2')}
        np.savez_compressed(f'{od}/ref_F_{kind}.npz', **keep)
    json.dump(dict(check="B0': V7-R2 replay", arm=arm, fold=0, repeats=[0, 1, 2], cases='1s,5s,10s,5q (fscil_chip_v7 default)',
                   source='runs_v7/EOC_f0', test_sw=A.test_sw), open(f'{od}/b0prime.json', 'w'), indent=1)
    with open(f'{od}/SHA256SUMS', 'w') as fh:
        for n in ('f_clite.npz', 'f_clite.json', 'ref_F_weights.npz', 'ref_F_scores.npz', 'b0prime.json'):
            fh.write(f'{vc.sha256_file(f"{od}/{n}")}  {n}\n')
    open(f'{od}/READY', 'w').write(time.strftime('%FT%TZ', time.gmtime()) + '\n')
    print(f"B0' package written: {od}", flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
