"""V8-C common module (docs/paper/evidence/v8c/ADDENDUM_V8C.md). Reuses the frozen V7 modules by import; edits none.

apply() points v7_common at the V8-C run root, freeze file, deviation log and fold-seed base, and (optionally) sets the
fine-tune seed. Every V8-C process calls it before it imports or runs a V7 step script, so that
  * vc.load_image refuses any non-15-degree image until FREEZE_V8C.sha256 verifies (the V7 guard, with the V8-C file);
  * vc.verify_freeze(script=...) checks the V8-C freeze list (which lists the reused V7 scripts with their V7 hashes);
  * vc.fold_seed(f) = 20280 + f, so every V7 random stream (shots, inits, orders, copies, pseudo split) is new;
  * vc.chip_lock() uses runs_v8c/chip.lock.
Partition, class draws and the test draw are defined here (names only). This module never prints an accuracy."""
import os, sys, json, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP)
import v7_common as vc            # noqa: E402

REPO = vc.REPO
CFG_PATH = f'{HERE}/v8c_config.json'
RUNS8 = f'{REPO}/runs_v8c'
EVID8 = f'{REPO}/docs/paper/evidence/v8c'
PROTOCOL8 = f'{EVID8}/ADDENDUM_V8C.md'
FREEZE8 = f'{EVID8}/FREEZE_V8C.sha256'
DEV8 = f'{EVID8}/DEVIATIONS_V8C.md'
CAND = f'{REPO}/docs/paper/evidence/v8c_prep/candidate_lists.json'
V7_MANIFESTS = f'{REPO}/runs_v7/manifests'
_CFG = None


def cfg():
    global _CFG
    if _CFG is None:
        _CFG = json.load(open(CFG_PATH))
    return _CFG


def ft_seed(fold, k):
    return 1000 + 10 * int(fold) + int(k)


def bb_name(fold, k):
    return f'EOC_f{int(fold)}_s{int(k)}'


def apply(ft_seed_value=None, root=None):
    """Point v7_common at V8-C. Idempotent. Must run before any V7 step script is imported or executed."""
    c = cfg()
    vc.RUNS = os.path.abspath(root or RUNS8)
    vc.FREEZE_FILE = FREEZE8
    vc.PREREG = EVID8
    vc.PROTOCOL = PROTOCOL8
    vc.DEVIATIONS = DEV8
    vc.C['SEED_BASE'] = int(c['seeds']['seed_base'])
    if ft_seed_value is not None:
        vc.C['FT']['seed'] = int(ft_seed_value)
    vc._FROZEN_OK = None
    return vc


def verify_freeze8(script=None):
    return vc.verify_freeze(freeze_file=FREEZE8, repo=REPO, script=script, deviations_file=DEV8)


# ------------------------------------------------------------------ partition (names only)
def types40(root=vc.DATA_ROOT):
    """The 40 V7 types in sorted order (vc.groups asserts the same set of 40)."""
    return sorted(sum(vc.groups(root), []))


def groups8(root=vc.DATA_ROOT, seed=None):
    seed = cfg()['seeds']['partition'] if seed is None else seed
    t = types40(root); perm = np.random.default_rng(int(seed)).permutation(len(t))
    g = [t[i] for i in perm]
    return [g[i * 5:(i + 1) * 5] for i in range(8)]


def fold_roles(f, G):
    return vc.fold_roles(f, G)


# ------------------------------------------------------------------ 15-degree draws via the frozen vc.draw_class
def draw15(idx, train_names, seed_pair=None):
    """band, guard, val, train, pool exactly as vc.draw_class (D-3..D-6, D-13a) with the V8-C class-draw seed.
    vc.draw_class consumes its generator in the order band, val, train, pool, test_30, test_45; the 15-degree draws are
    complete before any test draw, so placeholder test lists (never opened, never returned) leave them unchanged.
    Equality with the V7 manifests under seed [2027, 7] is checked by v8c_selftest.py."""
    seed_pair = list(cfg()['seeds']['class_draw'] if seed_pair is None else seed_pair)
    t30 = [f'XX_HH_30_0_{i}.tif' for i in range(vc.C['N_TEST30'])]
    t45 = [f'XX_HH_45_0_{i}.tif' for i in range(vc.C['N_TEST45'])]
    old = vc.C['CLASS_DRAW_SEED']
    try:
        vc.C['CLASS_DRAW_SEED'] = seed_pair
        d = vc.draw_class(idx, train_names, t30, t45)
    finally:
        vc.C['CLASS_DRAW_SEED'] = old
    for k in ('test30', 'test45'):
        d.pop(k)
    return d


# ------------------------------------------------------------------ test pool (names only)
def v7_test_names():
    """Every file name in any V7 manifest test role (fold and JOINT)."""
    out = set()
    for n in sorted(os.listdir(V7_MANIFESTS)):
        if n.endswith('.json') and not n.endswith('.meta.json') and (n.startswith('EOC_f') or n == 'JOINT.json'):
            m = json.load(open(f'{V7_MANIFESTS}/{n}'))
            for e in m['classes'].values():
                for r in ('test30', 'test45'):
                    out |= set(e.get(r, []))
    return out


def eligible_test(cls, cand=None):
    """30-degree names of the relaxed tier for one type, near duplicates removed, sorted."""
    cand = cand or json.load(open(CAND))
    tp = cfg()['test_pool']; rows = cand['per_type'][cls][tp['tier']]
    return sorted(r['name'] for r in rows if not any(r.get(fl) for fl in tp['exclude_flags']))


def draw_test(idx, names):
    """min(n, cap) names per type from rng([2028, 30, idx]), returned sorted; shared by all folds and backbones."""
    cap = int(cfg()['test_pool']['cap_per_type']); names = sorted(names)
    g = np.random.default_rng(list(cfg()['seeds']['test_draw']) + [int(idx)])
    n = min(len(names), cap)
    return sorted(names[i] for i in g.choice(len(names), n, replace=False))


def type_weights(y, nb=35):
    """Row weights for equal type weight within the base group and within the new group: w = 1 / n_class."""
    y = np.asarray(y); cnt = np.bincount(y, minlength=int(y.max()) + 1).astype(float)
    return 1.0 / cnt[y]


# ------------------------------------------------------------------ V8-C named streams (outside the V7 STREAM table)
def bitcheck_rows(seed, n_test_rows, n_pool_items, n_train_rows, n_test, n_pool, n_train):
    """Pre-registered bit-identity rows: the D-19 chip-check subset of the test rows (stream 2020, as V7), n_pool items of
    the 5 x (1 + 4 copies) pool images (stream 2021) and n_train training rows (stream 2022)."""
    c = cfg()['seeds']
    te = vc.chip_check_idx(seed, n_test_rows)[:n_test] if n_test == vc.C['N_CHIP_CHECK'] else \
        np.sort(vc.stream('chipcheck', seed).choice(n_test_rows, n_test, replace=False))
    po = np.sort(np.random.default_rng([int(seed), int(c['bitcheck_pool_stream'])]).choice(n_pool_items, n_pool, replace=False))
    tr = np.sort(np.random.default_rng([int(seed), int(c['bitcheck_train_stream'])]).choice(n_train_rows, n_train, replace=False))
    return te, po, tr


# ------------------------------------------------------------------ disk (ADDENDUM_V8C.md section 9, rule D)
DISK_START_GB = 12.0          # free space required before the run starts (estimate 10 GB persistent peak + margin)
DISK_STEP_GB = 2.0            # free space required before any step starts
EST_GB = dict(per_backbone_persistent=0.47, per_fold_arrays=0.30, per_backbone_transient=0.75, total_peak=10.0)


class DiskLow(RuntimeError):
    pass


def disk_free_gb(path):
    import shutil
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free / 1024 ** 3


def require_disk(path, gb):
    free = disk_free_gb(path)
    if free < gb:
        raise DiskLow(f'only {free:.1f} GB free under {path}; {gb:.1f} GB required (V8-C disk rule)')
    return free


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def manifest_sha(path):
    return vc.sha256_file(path)
