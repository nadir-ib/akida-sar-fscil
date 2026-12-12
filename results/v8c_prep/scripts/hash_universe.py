"""V8-C prep, exposure audit, step 1 (read-only on the data): pixel hashes and thumbnails of every ATRNet-STAR
civilian image (EOC_depression train / test_30 / test_45 / test_60 = the full 97,375-image universe; every other
EOC/SOC_40 split is a re-partition of these names, see exposure_audit.py).

Per image: sha1 of the uint8 'L' array (same function as exp/v7_make_manifests.pixel_dups / v7_data), sha1 of the raw
file bytes, and a 32x32 area-mean thumbnail (float16, z-scored) for a near-duplicate screen.
Also: for every other split (EOC_scene/pol/band/azimuth, SOC_40classes), a seeded sample of files whose pixel hash is
compared with the same-named EOC_depression file (does same name = same pixels?).

Output (default): <out>/universe_hashes.npz (names, class, dep, sha1_px, sha1_file, thumb) and <out>/othersplit_check.json
Run: python3 -I hash_universe.py [--out DIR] [--workers N]
Never writes inside data_atrnet; never imports repo code."""
import os, sys, json, hashlib, argparse, time
from multiprocessing import Pool
import numpy as np
from PIL import Image

ROOT = '/home/umut/DEV/Radar-Classification/data_atrnet/extracted'
EOC = 'EOC_depression'
SPLITS = ('train', 'test_30', 'test_45', 'test_60')


def one(path):
    b = open(path, 'rb').read()
    im = Image.open(path); a = np.array(im.convert('L'), dtype=np.uint8)
    h = a.shape[0] // 32 * 32 or a.shape[0]; w = a.shape[1] // 32 * 32 or a.shape[1]
    if a.shape[0] >= 32 and a.shape[1] >= 32:
        t = np.array(Image.fromarray(a).resize((32, 32), Image.BOX), dtype=np.float32)
    else:
        t = np.zeros((32, 32), np.float32)
    t = (t - t.mean()) / (t.std() + 1e-6)
    return (hashlib.sha1(a.tobytes()).hexdigest(), hashlib.sha1(b).hexdigest(), t.astype(np.float16), a.shape)


def listing():
    rows = []
    for s in SPLITS:
        for c in sorted(os.listdir(f'{ROOT}/{EOC}/{s}')):
            for f in sorted(os.listdir(f'{ROOT}/{EOC}/{s}/{c}')):
                if f.endswith('.tif'):
                    rows.append((f, c, int(f.split('_')[2]), f'{ROOT}/{EOC}/{s}/{c}/{f}'))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--n-other', type=int, default=300)
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); t0 = time.time()
    rows = listing()
    with Pool(A.workers) as P:
        res = P.map(one, [r[3] for r in rows], chunksize=256)
    names = np.array([r[0] for r in rows]); cls = np.array([r[1] for r in rows]); dep = np.array([r[2] for r in rows], np.int16)
    np.savez_compressed(f'{A.out}/universe_hashes.npz', names=names, cls=cls, dep=dep,
                        sha1_px=np.array([r[0] for r in res]), sha1_file=np.array([r[1] for r in res]),
                        thumb=np.stack([r[2] for r in res]), shape=np.array([r[3] for r in res], np.int16))
    # other splits: same name -> same pixels?
    px = {r[0]: x[0] for r, x in zip(rows, res)}
    rng = np.random.default_rng([2028, 1])
    other = {}
    for fam in ('EOC_scene', 'EOC_pol', 'EOC_band', 'EOC_azimuth', 'SOC_40classes'):
        for sub in sorted(os.listdir(f'{ROOT}/{fam}')):
            L = [(f, c) for c in sorted(os.listdir(f'{ROOT}/{fam}/{sub}')) for f in sorted(os.listdir(f'{ROOT}/{fam}/{sub}/{c}')) if f.endswith('.tif')]
            idx = rng.choice(len(L), min(A.n_other, len(L)), replace=False)
            same = diff = missing = 0
            for i in idx:
                f, c = L[i]
                h = one(f'{ROOT}/{fam}/{sub}/{c}/{f}')[0]
                if f not in px:
                    missing += 1
                elif px[f] == h:
                    same += 1
                else:
                    diff += 1
            other[f'{fam}/{sub}'] = dict(n_files=len(L), n_sampled=len(idx), same_pixels=same, different_pixels=diff, name_not_in_eoc_depression=missing)
    json.dump(dict(other_splits=other, n_universe=len(rows), wall_s=round(time.time() - t0, 1)), open(f'{A.out}/othersplit_check.json', 'w'), indent=1)
    print('done', len(rows), time.time() - t0)


if __name__ == '__main__':
    main()
