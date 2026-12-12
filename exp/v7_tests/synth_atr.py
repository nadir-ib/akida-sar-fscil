"""Synthetic ATRNet-STAR-format image tree (data tests and G2/G3 smoke runs only; never real images).
Same 40 type names as the real EOC set (so groups() equals the V6 groups), file names BAND_POL_DEP_AZ_ID.tif on a 5-degree grid,
15-degree training XML with one target_id and one subclass per type. Every .tif starts as an EMPTY placeholder: anything that
opens it as an image fails. fill() then writes random uint8 128x128 images only for the files a manifest lists."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v7_common as vc

XML = '''<?xml version="1.0" encoding="utf-8"?>
<annotation>
   <filename>{name}</filename>
   <object><target_id>{tid}</target_id><class>Car</class><subclass>{sub}</subclass><type>{cls}</type></object>
   <sensor><band>{band}</band><polarization>{pol}</polarization><depression_angle>15°</depression_angle><target_azimuth_angle>{az}°</target_azimuth_angle></sensor>
</annotation>
'''
BANDS = [('KU', 'HH'), ('KU', 'HV'), ('X', 'HH'), ('X', 'VV'), ('KU', 'VH'), ('X', 'HV')]


def types():
    return sorted(sum(vc.groups(vc.DATA_ROOT), []))           # names only


def make_tree(root, n_az=72, per_az=6, n_test=420, seed=0):
    r = np.random.default_rng(seed); ids = iter(r.permutation(10 ** 6))
    T = types()
    for s in ('train', 'test'):
        for c in T:
            os.makedirs(f'{root}/SOC_40classes/{s}/{c}', exist_ok=True)
    for i, c in enumerate(T):
        for split, dep in (('train', 15), ('test_30', 30), ('test_45', 45)):
            d = f'{root}/{vc.EOC}/{split}/{c}'; os.makedirs(d, exist_ok=True)
            if split == 'train':
                rows = [(a, k) for a in range(0, 5 * n_az, 5) for k in range(per_az)]
            else:
                rows = [(int(a), k) for k, a in enumerate(r.choice(np.arange(0, 360, 5), n_test))]
            for a, k in rows:
                b, p = BANDS[k % len(BANDS)]; name = f'{b}_{p}_{dep}_{a}_{next(ids):06d}.tif'
                open(f'{d}/{name}', 'wb').close()
                if split == 'train':
                    open(f'{d}/{name[:-4]}.xml', 'w').write(XML.format(name=name, tid=i + 1, sub=f'Sub{i % 7}', cls=c, band=b, pol=p, az=a))
    return root


def fill(root, manifest, roles=('train', 'val', 'pool', 'test30', 'test45'), seed=1):
    """Random uint8 images for every listed file of the given roles (deterministic per file name)."""
    from PIL import Image
    split = dict(train='train', val='train', pool='train', test30='test_30', test45='test_45')
    n = 0
    for c, e in manifest['classes'].items():
        for r in roles:
            for name in e.get(r, []):
                p = f'{root}/{vc.EOC}/{split[r]}/{c}/{name}'
                if os.path.getsize(p) == 0:
                    g = np.random.default_rng([seed, int(name.split('_')[-1][:-4])])
                    Image.fromarray(g.integers(0, 256, (128, 128), dtype=np.uint8)).save(p, format='TIFF'); n += 1
    return n


def write_freeze(path, files):
    open(path, 'w').write(''.join(f'{vc.sha256_file(f)}  {os.path.abspath(f)}\n' for f in files))
    return path
