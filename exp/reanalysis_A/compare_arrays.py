"""Reanalysis A stage A: compare V6 data arrays regenerated under the pin (runs_reanalysis_A/arrays/...) with the saved
V6 arrays.npz bit for bit, and the manifest file lists. Usage: compare_arrays.py <saved_run_dir> <regen_run_dir> <out_json>"""
import sys, json, hashlib, numpy as np
s, r, o = sys.argv[1:4]
A, B = np.load(f'{s}/arrays.npz'), np.load(f'{r}/arrays.npz')
sha = lambda v: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16]
res = {'keys_equal': sorted(A.files) == sorted(B.files), 'arrays': {}}
for k in A.files:
    a, b = A[k], B[k]; eq = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    res['arrays'][k] = dict(shape=list(a.shape), dtype=str(a.dtype), equal=bool(eq), sha_saved=sha(a), sha_regen=sha(b))
ms, mr = json.load(open(f'{s}/manifest.json')), json.load(open(f'{r}/manifest.json'))
res['manifest_files_equal'] = ms['files'] == mr['files']
res['manifest_config_equal'] = ms.get('config') == mr.get('config')
res['all_equal'] = res['keys_equal'] and res['manifest_files_equal'] and all(v['equal'] for v in res['arrays'].values())
json.dump(res, open(o, 'w'), indent=1); print(s, 'ALL_EQUAL', res['all_equal'], 'config_equal', res['manifest_config_equal'])
