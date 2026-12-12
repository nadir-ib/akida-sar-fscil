"""Addendum V7-M manifest: every file by role, from file NAMES and the 17 deg TRAINING xml only (no image is opened; no
15 deg xml is read; the 15 deg directory is only listed). Pre-freeze; the manifest is hashed into FREEZE_M.sha256.
Roles (class ids: base 0..3 = BTR70, 2S1, BRDM2, BMP2 in FCPC Table 1 order; new 4..9 = published session order):
  base val   : V6 mstar_data.py band, unchanged: files sorted by azimuth (np.argsort), a contiguous run of
               round(0.20 n) files from a start drawn by rng([0, 1717]) (consumed once per base class in Table 1 order).
  base guard : V7 D-13a adapted: every non-validation file whose azimuth lies within 5 deg (circular) of any validation
               azimuth; used neither for training nor validation.
  base train : the remaining 17 deg files of the serial.
  new pool   : every 17 deg file of the new serial, with its azimuth (shots are drawn from it).
  test       : every 15 deg file of the 10 serials (names only).
Run: python exp/addendum_mstar/make_manifest.py [--root R] [--out F] [--v6-manifest F]"""
import os, sys, json, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import mstar_common as mc
import v7_common as vc

V6_MANIFEST = f'{mc.REPO}/runs_v6/mstar/MSTAR_fscil/manifest.json'


def files_sha(classes):
    return hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest()[:16]


def build(root=None, expect=None):
    root = root or mc.ROOT_M; expect = expect or mc.EXPECT
    rng = np.random.default_rng(mc.SPLIT_SEED); classes = {}
    for cid, (c, suf) in enumerate(mc.BASE + mc.NOVEL):
        tr, te = mc.files(root, 'train', c, suf), mc.files(root, 'test', c, suf)
        assert (len(tr), len(te)) == tuple(expect[c]), f'{c} counts {len(tr), len(te)} != {expect[c]}'
        assert not (set(tr) & set(te)), c
        info = [mc.train_xml(root, c, f) for f in tr]
        assert all(d.startswith('17') for _, d in info), f'{c}: training file not at 17 deg'
        az = np.array([a for a, _ in info]); assert np.all(az == np.round(az)), f'{c}: non-integer azimuth'
        az = az.astype(int)
        e = dict(id=cid, role='base' if cid < mc.NB else 'new', serial_suffix=suf, test=te)
        if cid < mc.NB:                                          # V6 band rule, byte-for-byte (mstar_data.py lines 43-46)
            order = np.argsort(az); n = len(tr)
            nv = int(round(n * mc.VAL_FRAC)); start = int(rng.integers(n))
            vi = set(order[(start + np.arange(nv)) % n].tolist())
            band = sorted({int(az[j]) for j in vi})
            gi = {j for j in range(n) if j not in vi and min(mc.circ(az[j], b) for b in band) <= mc.GUARD_DEG}
            ti = [j for j in range(n) if j not in vi and j not in gi]
            e.update(val=[tr[j] for j in range(n) if j in vi], val_az=[int(az[j]) for j in range(n) if j in vi],
                     guard=[tr[j] for j in sorted(gi)], train=[tr[j] for j in ti], train_az=[int(az[j]) for j in ti],
                     band_az=band)
            assert all(min(mc.circ(az[j], b) for b in band) > mc.GUARD_DEG for j in ti)
            assert len(e['val']) + len(e['guard']) + len(e['train']) == n
        else:
            e.update(pool=list(tr), pool_az=[int(a) for a in az])
            assert len(set(e['pool_az'])) >= vc.C['POOL_MIN_AZ']
        classes[c] = e
    return classes


def v6_val_check(classes, path=V6_MANIFEST):
    """The validation lists must equal V6's (runs_v6/mstar/MSTAR_fscil/manifest.json) when that manifest exists."""
    if not os.path.exists(path):
        return None
    v6 = json.load(open(path))['files']
    return {c: bool(sorted(v6[c]['val']) == sorted(e['val'])) for c, e in classes.items() if e['role'] == 'base'}


def manifest(root=None, expect=None, v6_path=V6_MANIFEST):
    classes = build(root, expect)
    m = dict(protocol=mc.PROTOCOL_TAG, benchmark='MSTAR-FSCIL (Guan et al. 2025, Table 1)', seed=mc.SEED_M,
             split_seed=mc.SPLIT_SEED, guard_deg=mc.GUARD_DEG, val_frac=mc.VAL_FRAC,
             base_types=[c for c, _ in mc.BASE], new_types=[c for c, _ in mc.NOVEL],
             session_order=[c for c, _ in mc.NOVEL], classes=classes, files_sha=files_sha(classes),
             counts={c: {k: len(v) for k, v in e.items() if k in ('train', 'val', 'guard', 'pool', 'test')}
                     for c, e in classes.items()},
             v6_val_identical=v6_val_check(classes, v6_path),
             note='names and 17 deg training xml only; no image opened; 15 deg directory listed, never read')
    return m


def load(path=None):
    m = json.load(open(path or mc.MANIFEST))
    assert m['protocol'] == mc.PROTOCOL_TAG and files_sha(m['classes']) == m['files_sha'], 'manifest corrupted'
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=None); ap.add_argument('--out', default=mc.MANIFEST)
    ap.add_argument('--v6-manifest', default=V6_MANIFEST)
    A = ap.parse_args(argv)
    if os.path.exists(A.out) and os.path.abspath(A.out) == os.path.abspath(mc.MANIFEST) and os.path.exists(mc.FREEZE_M):
        raise SystemExit('manifest is frozen (FREEZE_M.sha256 exists); refusing to rewrite')
    m = manifest(A.root, None, A.v6_manifest)
    vc.atomic_json(A.out, m)
    print(f'manifest written: {A.out} files_sha {m["files_sha"]} v6_val_identical {m["v6_val_identical"]}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
