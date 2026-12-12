"""V8-C prep, exposure audit, step 2: find every artefact in the repo that lists ATRNet-STAR civilian image names.
Scans text-like files (json, txt, log, csv, md, py, sh ...) for names BAND_POL_DEP_AZ_ID.tif and .npz archives for
string-typed members only (the npz member header is read first; numeric members - features, scores, predictions,
images - are never loaded). Skips data_atrnet, data_sample, sources, virtualenvs, model files.
Output: JSON {relative path: sorted list of names}. Run: python3 -P scan_name_lists.py OUT.json"""
import os, re, json, sys, zipfile
import numpy as np
R = '/home/umut/DEV/Radar-Classification'
RX = re.compile(rb'(?:KU|X|[A-Z]{1,3})_(?:HH|HV|VH|VV)_(?:15|30|45|60)_\d+_\d+\.tif')
SKIP = ('data_atrnet', 'data_sample', 'sources', '.venv', 'venv', 'feasibility/imagenette2-160', 'node_modules', '.git',
        'docs/paper/evidence/v8c_prep')
BIN = ('.h5', '.fbz', '.tgz', '.pdf', '.png', '.tif', '.docx', '.pyc', '.ots', '.tsr', '.tsq', '.jpg', '.zip', '.keras', '.npy')


def npz_names(p):
    out = set()
    with zipfile.ZipFile(p) as z:
        for m in z.namelist():
            if not m.endswith('.npy'):
                continue
            with z.open(m) as fh:
                ver = np.lib.format.read_magic(fh)
                shape, fortran, dtype = np.lib.format._read_array_header(fh, ver)
                if dtype.kind not in 'US':
                    continue                              # numeric member: never loaded
                a = np.lib.format.read_array(z.open(m), allow_pickle=False)
            for x in a.ravel():
                s = x if isinstance(x, bytes) else str(x).encode()
                out |= {t.decode() for t in RX.findall(s)}
    return out


def one(p):
    f = os.path.basename(p)
    try:
        if f.endswith('.npz'):
            names = npz_names(p)
        else:
            if os.path.getsize(p) > 2e9:
                return p, None
            b = open(p, 'rb').read()
            if b'.tif' not in b:                          # fast prefilter (most result JSONs list no file names)
                return p, None
            names = {t.decode() for t in RX.findall(b)}
    except Exception as e:
        print('ERR', p, e, file=sys.stderr); return p, None
    return p, (sorted(names) if names else None)


paths = []
for dp, dn, fn in os.walk(R):
    rel = os.path.relpath(dp, R)
    if any(rel == s or rel.startswith(s + '/') for s in SKIP):
        dn[:] = []; continue
    for f in fn:
        p = os.path.join(dp, f)
        if f.endswith(BIN) or os.path.islink(p):
            continue
        paths.append(p)
from multiprocessing import Pool
res = {}
with Pool(8) as P:
    for p, nm in P.imap_unordered(one, paths, chunksize=64):
        if nm:
            res[os.path.relpath(p, R)] = nm
json.dump(res, open(sys.argv[1], 'w'))
print(len(res), 'files list names')
