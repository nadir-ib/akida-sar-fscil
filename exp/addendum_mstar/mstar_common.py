"""Addendum V7-M (MSTAR-FSCIL, descriptive pinned replication): shared constants, guarded image loader, addendum freeze
check, the published fixed session order, and the test_45 placeholder. Reuses V7 modules by import; edits none of them.
Never prints an accuracy. Never opens the akida device (the chip is opened only by the frozen V7 extraction code and by
fscil_mstar.py main() under the V7 chip lock).

Benchmark (Guan et al., Remote Sens. 17:3518, 2025, Sec. 4.1.1 / Table 1 / Sec. 4.2-4.3; sources/Guan2025_RemoteSens_FCPC.txt):
base BTR70 (c71), 2S1 (b01), BRDM2 (E-71), BMP2 (9563) at 17 deg; six 1-way 5-shot sessions in the fixed order ZIL131, T62,
D7, BTR60, T72 (132), ZSU234; test = every 15 deg image of the same serials; T = 10 trials; Acc on seen classes, Avg Acc,
PD = A1 - A7. Serial -> file-suffix map and expected counts: exp/mstar_data.py (V6; imported, unchanged)."""
import os, sys, re, json, contextlib
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP)
import numpy as np
import v7_common as vc
import mstar_data as md                      # V6 constants: BASE, NOVEL (published order), EXPECT, VAL_FRAC

REPO = vc.REPO
ROOT_M = md.ROOT                             # .../data_atrnet/extracted/SOC_50classes
RUNS_M = f'{REPO}/runs_v7_addendum_mstar'
RUN = f'{RUNS_M}/MSTAR'
EVID = f'{REPO}/docs/paper/evidence/v7_addendum/mstar'
ADDENDUM = f'{REPO}/docs/paper/evidence/v7_addendum/ADDENDUM_V7_M.md'
FREEZE_M = f'{EVID}/FREEZE_M.sha256'
MANIFEST = f'{EVID}/manifest_M.json'
RESULT = f'{EVID}/mstar_result.json'
HASH_LOG = f'{EVID}/RESULT_HASHES.sha256'
PROTOCOL_TAG = 'ADDENDUM_V7_M'

BASE = list(md.BASE)                         # [(type dir, serial suffix)], ids 0..3 in FCPC Table 1 order
NOVEL = list(md.NOVEL)                       # ids 4..9 = published session order
EXPECT = dict(md.EXPECT)                     # (train 17 deg, test 15 deg) file counts per serial
NB, NN = len(BASE), len(NOVEL); NC = NB + NN
NEW_IDS = list(range(NB, NC))
SEED_M = 20470                               # V7 streams keyed by this seed (V7 folds 20270-20277, JOINT 20370)
SPLIT_SEED = [0, 1717]                       # V6 mstar_data.py band generator (validation identical to V6)
VAL_FRAC = md.VAL_FRAC                       # 0.20
GUARD_DEG = vc.C['GUARD_DEG']                # V7 D-13a guard (5 deg), adapted to 1-degree MSTAR azimuths
K_SHOT = 5
R_TRIALS = 10                                # published T = 10
CASES_CHIP = [(K_SHOT, 'seq')]               # six 1-way 5-shot sessions, fixed order (patched sessions_for)
CASES_HOST = [(K_SHOT, 'seq'), (K_SHOT, 'step')]   # 'step' = one 6-way session with the SAME shots: saves final scores
ARMS_M = ('F', 'F_sw', 'F_sw_alt')
MSTAR_TYPES = {c for c, _ in BASE + NOVEL}

# FCPC Table 5 (MSTAR-FSCIL), sources/Guan2025_RemoteSens_FCPC.txt lines 760-779 (table rows 765-779): sessions 1-7, Avg Acc, PD (percent).
FCPC_TABLE5 = {
    'Ft-CNN': [98.94, 76.21, 62.01, 52.02, 47.55, 43.08, 38.12, 59.70, 60.82],
    'Oracle': [98.94, 85.05, 77.17, 78.30, 73.86, 70.34, 67.10, 78.68, 31.84],
    'iCaRL': [92.12, 83.08, 73.46, 66.41, 65.04, 60.42, 54.27, 70.69, 37.85],
    'EEIL': [98.94, 81.76, 70.77, 62.78, 63.35, 61.55, 56.68, 70.83, 42.26],
    'LUCIR': [99.89, 90.07, 76.97, 72.60, 70.33, 66.67, 60.89, 76.77, 39.00],
    'TOPIC': [91.10, 85.27, 72.77, 63.25, 61.24, 56.03, 50.03, 68.53, 41.07],
    'ERDIL': [98.94, 87.92, 76.02, 70.14, 68.66, 64.17, 57.94, 74.83, 41.00],
    'IDLVQC': [97.02, 83.75, 71.12, 62.27, 59.54, 54.71, 49.20, 68.23, 47.82],
    'CEC': [90.54, 80.52, 72.27, 72.53, 66.97, 61.76, 57.97, 71.79, 32.57],
    'FACT': [98.85, 87.36, 67.14, 64.24, 49.50, 46.69, 45.01, 65.54, 53.84],
    'ALICE': [97.55, 86.83, 72.36, 66.73, 63.05, 59.36, 54.44, 71.47, 43.11],
    'SAVC': [97.10, 89.43, 79.64, 75.66, 72.47, 68.48, 64.64, 78.20, 32.46],
    'CPL': [99.89, 90.41, 78.32, 74.93, 73.04, 69.66, 63.66, 78.56, 36.23],
    'AASC': [99.89, 89.73, 76.33, 73.64, 71.46, 66.97, 62.31, 77.19, 37.58],
    'FCPC': [99.47, 94.48, 85.28, 82.10, 78.31, 74.26, 67.32, 83.03, 32.15],
}
FCPC_SOURCE = 'Guan et al., Remote Sens. 17:3518 (2025), Table 5; sources/Guan2025_RemoteSens_FCPC.txt lines 760-779 (rows 765-779)'
COMPARABILITY = ('Descriptive placement only. The published methods use an ImageNet ResNet-18 trained on the base session '
                 '(64x64 input, SGD 50 epochs, rotation augmentation, GPU) and the 15 deg set as validation; this addendum '
                 'uses the vendor AkidaNet-0.5 edge model fine-tuned on the base classes (224x224 bilinear input, V7 recipe), '
                 'a 1-bit spike-generator feature, validation from a 17 deg azimuth band, acquisition-distinct shots and '
                 'exact tie credit; the BMP2 9563 test set has 195 files here (196 in FCPC Table 1). No rank or '
                 'superiority statement is made.')


# ------------------------------------------------------------------ names, azimuths
def files(root, split, c, suf):
    return sorted(f for f in os.listdir(f'{root}/{split}/{c}') if f.endswith(f'.{suf}.tif'))


AZ_RE = re.compile(r'<target_azimuth_angle>(.*?)</target_azimuth_angle>')
DEP_RE = re.compile(r'<depression_angle>(.*?)</depression_angle>')


def train_xml(root, c, f):
    """(azimuth, depression) from the 17 deg TRAINING xml only (mstar_data.azimuth rule). Test xml is never read."""
    x = open(f'{root}/train/{c}/{f[:-4]}.xml').read()
    az = float(AZ_RE.search(x)[1].strip().rstrip('°')); dep = DEP_RE.search(x)[1].strip()
    return az, dep


def circ(a, b):
    return vc.circ(a, b)


# ------------------------------------------------------------------ freeze (addendum) and guarded loader
def listed_m(freeze_file):
    """{path: sha256} of the 'sha256  path' lines (a later line for the same path supersedes, as in V7)."""
    out = {}
    for line in open(freeze_file):
        line = line.strip()
        if line and not line.startswith('#'):
            h, p = line.split(None, 1); out[p.lstrip('*')] = h
    return out


def verify_freeze_m(script=None, freeze_file=None):
    """Strict addendum freeze check (pre-freeze verification MAJOR-1): the first line must be a parseable
    '# frozen_at <ISO 8601 UTC>' header; every member that freeze_m.members() produces now (addendum, manifest, addendum
    code and tests, imported V7 modules, harness, mstar_data, FREEZE_V7, vendor .h5) must be listed; every listed hash must
    match (frozen V7 verifier); the calling script must be listed. An empty or partial file is refused."""
    ff = freeze_file or FREEZE_M
    if not os.path.exists(ff):
        raise vc.FreezeError(f'no addendum freeze file {ff}')
    vc.freeze_time(ff)                                        # raises FreezeError unless the header parses with a zone
    import freeze_m                                           # lazy: freeze_m imports this module
    listed = listed_m(ff)
    try:
        members = freeze_m.members()
    except SystemExit as e:
        raise vc.FreezeError(f'freeze member missing on disk: {e}')
    missing = [m for m in members if m not in listed]
    if missing:
        raise vc.FreezeError(f'addendum freeze file does not list {len(missing)} member(s), e.g. {missing[:3]}')
    return vc.verify_freeze(freeze_file=ff, repo=REPO, script=script)


def freeze_sha_m(freeze_file=None):
    return vc.sha256_file(freeze_file or FREEZE_M)


_OK = {}


def load_image_m(path, root=None, freeze_check=None):
    """The only image loader of the addendum. Under `root` (default the real SOC_50classes): train/<MSTAR type>/ is
    allowed (17 deg); test/ requires the addendum freeze check to pass in this process (checked BEFORE the file is
    opened); any other path under the real data root is refused."""
    root = os.path.realpath(root or ROOT_M) + os.sep
    p = os.path.realpath(path); data = os.path.realpath(vc.DATA_ROOT) + os.sep
    if p.startswith(root + 'train' + os.sep):
        if p[len(root + 'train' + os.sep):].split(os.sep)[0] not in MSTAR_TYPES:
            raise vc.FreezeError(f'not an MSTAR-FSCIL type: {path}')
    elif p.startswith(root + 'test' + os.sep):
        if p[len(root + 'test' + os.sep):].split(os.sep)[0] not in MSTAR_TYPES:
            raise vc.FreezeError(f'not an MSTAR-FSCIL type: {path}')
        key = (root, freeze_check)
        if key not in _OK:
            try:
                (freeze_check or verify_freeze_m)(); _OK[key] = True
            except vc.FreezeError:
                _OK[key] = False; raise
        if not _OK[key]:
            raise vc.FreezeError(f'15 deg test image before the addendum freeze: {path}')
    elif p.startswith(data) or not p.startswith(root):
        raise vc.FreezeError(f'path outside the MSTAR-FSCIL tree: {path}')
    from PIL import Image
    return np.array(Image.open(p).convert('L'), dtype=np.uint8)


def backbone_after_freeze(run=None, freeze_file=None):
    """V7 D-10 analogue: the addendum backbone must postdate '# frozen_at' of FREEZE_M and carry its SHA-256."""
    run = run or RUN; ff = freeze_file or FREEZE_M
    p = f'{run}/B1ft/model_quant_trunk.h5'
    if not os.path.exists(p):
        raise vc.FreezeError(f'no backbone {p}')
    if os.path.getmtime(p) < vc.freeze_time(ff):
        raise vc.FreezeError(f'backbone older than the addendum freeze: {p}')
    man = json.load(open(f'{run}/B1ft/manifest.json'))
    if man.get('freeze_sha256') != vc.sha256_file(ff):
        raise vc.FreezeError('backbone manifest lacks the addendum freeze SHA-256')
    return p


# ------------------------------------------------------------------ fixed published session order
@contextlib.contextmanager
def fixed_order():
    """Within the block, v7_common.sessions_for returns the published fixed order for mode 'seq' (one new class per
    session, ids 4..9 = ZIL131, T62, D7, BTR60, T72, ZSU234) and the frozen rule for 'step'. The frozen run_rep functions
    of fscil_chip_v7 and host_baselines_v7 look sessions_for up on the v7_common module, so they run unchanged."""
    orig = vc.sessions_for

    def sessions_for(mode, seed, rep, new_cls):
        if mode == 'seq':
            assert list(new_cls) == NEW_IDS, new_cls
            return [[c] for c in NEW_IDS]
        return orig(mode, seed, rep, new_cls)
    vc.sessions_for = sessions_for
    try:
        yield
    finally:
        vc.sessions_for = orig


# ------------------------------------------------------------------ test_45 placeholder (no test_45 in this benchmark)
def placeholder_idx(yte):
    """One row per class (first occurrence): the frozen run_rep functions always score a 'test45' set; it is filled with
    these test rows and every test45 entry is deleted from the outputs (meaningless by construction)."""
    yte = np.asarray(yte)
    return np.array([int(np.where(yte == c)[0][0]) for c in range(NC)])


def with_placeholder(Z, Zc=None):
    Z = dict(Z); ix = placeholder_idx(Z['yte'])
    Z['Fte45'] = Z['Fte'][ix]; Z['yte45'] = Z['yte'][ix]
    if Zc is not None:
        Zc = dict(Zc); Zc['Cte45'] = Zc['Cte'][ix]
    return Z, Zc


def strip45(o):
    """Remove every 'test45' key (recursively) from a run row."""
    if isinstance(o, dict):
        return {k: strip45(v) for k, v in o.items() if k != 'test45'}
    if isinstance(o, list):
        return [strip45(v) for v in o]
    return o


def check_meta(meta):
    assert meta['n_base'] == NB and meta['n_new'] == NN, (meta['n_base'], meta['n_new'])
    assert int(meta['seed']) == SEED_M or meta.get('synthetic'), meta['seed']


if __name__ == '__main__':
    if len(sys.argv) >= 2 and sys.argv[1] == 'verify':
        try:
            verify_freeze_m(script=sys.argv[2] if len(sys.argv) > 2 else None)
        except vc.FreezeError as e:
            print(f'ADDENDUM FREEZE CHECK FAILED: {e}', file=sys.stderr); sys.exit(1)
        sys.exit(0)
    if len(sys.argv) == 2 and sys.argv[1] == 'check-backbone':
        try:
            backbone_after_freeze()
        except vc.FreezeError as e:
            print(f'BACKBONE CHECK FAILED: {e}', file=sys.stderr); sys.exit(1)
        sys.exit(0)
    print(__doc__)
