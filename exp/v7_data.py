"""V7 data helpers shared by the G1 scripts (c1 PLAN §4.2-§4.6, §4.9). Kept out of v7_common.py, which is not edited here.
Manifest loading and the image-loading order of arrays.npz, the V6 preprocessing (float32 reference and the chunked uint8
path, c1 §4.4), the V6 fine-tune shift augmentation, the V6 new-pool copy rule (--aug-np), trunk loading, retry rule (R11).
Every image goes through v7_common.load_image (A6). This module never prints an accuracy."""
import os, sys, json, hashlib, resource, subprocess, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc

C = vc.C
SPLIT = dict(train='train', val='train', pool='train', test30='test_30', test45='test_45')
ROLE_KEYS = dict(train=('Xtr', 'ytr', 'tr_az'), val=('Xva', 'yva', 'va_az'), pool=('Xnp', 'ynp', 'pool_az'),
                 test30=('Xte', 'yte', None), test45=('Xte45', 'yte45', None))
PY = '/home/umut/DEV/neuromorphic/venv/bin/python'
JOINT_SEED = C['JOINT_SEED']                               # = SEED_BASE + 100 (v7_common)


# ------------------------------------------------------------------ freeze time (AUDIT_A B1)
def freeze_time(freeze_file=None):
    """Fixed freeze time from the first line '# frozen_at <ISO8601>' (v7_common.freeze_time); not the file mtime."""
    return vc.freeze_time(freeze_file)


def assert_backbones_after_freeze(runs=None, freeze_file=None):
    """D-10/A12 runner guard: no fold or JOINT backbone under runs_v7 (B1ft/model_quant_trunk.h5) is older than the
    fixed freeze time. Returns the list of backbones checked."""
    import glob
    runs = runs or vc.RUNS; t = freeze_time(freeze_file)
    hs = sorted(glob.glob(f'{runs}/*/B1ft/model_quant_trunk.h5'))
    old = [p for p in hs if os.path.getmtime(p) < t]
    if old:
        raise vc.FreezeError(f'backbones older than the freeze: {old}')
    return hs


def require_freeze(flag, script):
    """M5: step scripts call this with --require-freeze; returns the verified freeze-file SHA-256 (for the meta)."""
    if not flag:
        return None
    vc.verify_freeze(script=script)
    return vc.sha256_file(vc.FREEZE_FILE)


def fsync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# ------------------------------------------------------------------ manifests
def files_sha(classes):
    return hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest()[:16]


def load_manifest(path):
    m = json.load(open(path))
    assert m.get('protocol') == 'FROZEN_PROTOCOL_V7', path
    assert files_sha(m['classes']) == m['files_sha'], f'files_sha mismatch in {path}'
    return m


def class_order(m):
    """Classes in class-id order (V7_SCHEMA): base sorted 0..34, new G_f order 35..39; JOINT: sorted 0..39."""
    cl = sorted(m['classes'].items(), key=lambda kv: kv[1]['id'])
    assert [v['id'] for _, v in cl] == list(range(len(cl)))
    return cl


def role_paths(m, root, role):
    """[(path, label, name)] for one role in class-id order; new-pool labels are local (0..4)."""
    out = []
    for c, e in class_order(m):
        if role not in e:
            continue
        lab = e['id'] - C['N_BASE'] if role == 'pool' else e['id']
        out += [(f'{root}/{vc.EOC}/{SPLIT[role]}/{c}/{n}', lab, n) for n in e[role]]
    return out


def load_roles(m, root, roles, loader=None):
    """Arrays of the given roles (V7_SCHEMA names). Images through v7_common.load_image only. Returns (arrays, pixel hashes)."""
    loader = loader or vc.load_image
    arr, hashes = {}, {}
    for role in roles:
        rows = role_paths(m, root, role)
        if not rows:
            continue
        kx, ky, kaz = ROLE_KEYS[role]
        X = np.empty((len(rows), 128, 128, 1), np.uint8); hs = []
        for i, (p, _, _) in enumerate(rows):
            im = loader(p)
            assert im.shape == (128, 128) and im.dtype == np.uint8, (p, im.shape, im.dtype)
            X[i, ..., 0] = im; hs.append(hashlib.sha1(im.tobytes()).hexdigest())
        arr[kx] = X; arr[ky] = np.array([r[1] for r in rows], np.int32); hashes[role] = hs
        if kaz:
            arr[kaz] = np.array([vc.parse_name(r[2])[3] for r in rows], np.int32)
    if 'pool_az' in arr:
        ref = [a for _, e in class_order(m) if 'pool' in e for a in e['pool_az']]
        assert arr['pool_az'].tolist() == ref, 'pool_az differs from the manifest'
    return arr, hashes


def dup_check(hashes):
    """A11.3: no pixel-identical image in two roles (abort). Within-role duplicates are counted, not fatal."""
    roles_of = {}
    for role, hs in hashes.items():
        for h in hs:
            roles_of.setdefault(h, set()).add(role)
    cross = {h: sorted(r) for h, r in roles_of.items() if len(r) > 1}
    assert not cross, f'pixel-identical images across roles: {list(cross.items())[:5]} ({len(cross)} hashes)'
    return {role: int(len(hs) - len(set(hs))) for role, hs in hashes.items()}


# ------------------------------------------------------------------ preprocessing (V6 rules)
def prep_v6(X):
    """V6 fine-tune path (exp/pt_finetune.py prep): one float32 array. Reference for U15/F6' only."""
    import tensorflow as tf
    return tf.repeat(tf.image.resize(tf.cast(X, tf.float32), (224, 224)), 3, -1).numpy().round().clip(0, 255)


def prep_uint8(X, chunk=1024):
    """c1 §4.4: bilinear 128->224, grey -> 3 channels, rounded, clipped, uint8; chunked into a preallocated array."""
    import tensorflow as tf
    out = np.empty((len(X), 224, 224, 3), np.uint8)
    for i in range(0, len(X), chunk):
        Y = tf.image.resize(tf.cast(X[i:i + chunk], tf.float32), (224, 224), method='bilinear')
        out[i:i + chunk] = np.clip(np.round(tf.repeat(Y, 3, axis=-1).numpy()), 0, 255).astype(np.uint8)
    return out


def shift_aug(Z, r, mx=8):
    """V6 pt_finetune.shift_aug, unchanged."""
    o = np.empty_like(Z)
    for i in range(len(Z)):
        dx, dy = r.integers(-mx, mx + 1, 2); o[i] = np.roll(np.roll(Z[i], dy, 0), dx, 1)
    return o


def ft_augment(Xtr, ytr, seed):
    """V6 recipe: training images plus FT_SHIFT_COPIES circularly shifted copies from rng(seed + 1)."""
    arng = np.random.default_rng(seed + 1)
    Xa = np.concatenate([Xtr] + [shift_aug(Xtr, arng, C['SHIFT_PX']) for _ in range(C['FT_SHIFT_COPIES'])])
    return Xa, np.concatenate([ytr] * (1 + C['FT_SHIFT_COPIES']))


def np_copies(Xn, seed, n=None):
    """V6 extract_features_v6.py --aug-np rule, stream 'copies' = rng([seed, 8808]). Returns (N, n, 128, 128, 1)."""
    n = C['N_COPIES'] if n is None else n; r = vc.stream('copies', seed); s = C['SHIFT_PX']
    return np.stack([np.stack([np.roll(np.roll(x, r.integers(-s, s + 1), 0), r.integers(-s, s + 1), 1) for x in Xn])
                     for _ in range(n)], 1)


# ------------------------------------------------------------------ models, resources, retries
def load_trunk(model_dir, ceil=None):
    """B1-ft trunk (cut at spike_generator/relu); optional C-lite ceiling set as in V6. Returns (q, L, CEIL)."""
    import tensorflow as tf
    from cnn2snn import load_quantized_model, set_akida_version, AkidaVersion
    with set_akida_version(AkidaVersion.v1):
        q = load_quantized_model(f'{model_dir}/model_quant_trunk.h5')
    L = q.get_layer('spike_generator/relu')
    if ceil is not None:
        L.max_value_ = tf.constant(ceil, dtype=tf.float32); L.step_ = tf.constant(ceil / float(L.levels), dtype=tf.float32)
    return q, L, float(np.array(L.max_value_))


def weights_sha(model):
    h = hashlib.sha256()
    for w in model.get_weights():
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def threads():
    import tensorflow as tf
    return dict(cpu_count=os.cpu_count(), intra_op=tf.config.threading.get_intra_op_parallelism_threads(),
                inter_op=tf.config.threading.get_inter_op_parallelism_threads(),
                OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'), TF_DETERMINISTIC_OPS=os.environ.get('TF_DETERMINISTIC_OPS'))


def env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES='-1', TF_USE_LEGACY_KERAS='1', TF_CPP_MIN_LOG_LEVEL='3',
                TMPDIR=f'{vc.RUNS}/tmp')


RETRY_RC = (124, 75)                                           # timeout; chip lock held past V7_CHIP_WAIT (AUDIT_A M4)


def run_step(cmd, out=None, tries=5, timeout=7200, log=None):
    """R11: skip if `out` validates; retry only on a signal (rc < 0), a timeout (124) or a held chip lock (75);
    any other rc > 0 is a real error (raises)."""
    if out and vc.validate_output(out):
        return []
    hist = []
    for t in range(1, tries + 1):
        t0 = time.time()
        try:
            rc = subprocess.run([PY] + cmd, cwd=vc.REPO, env=env(), timeout=timeout,
                                stdout=log, stderr=subprocess.STDOUT if log else None).returncode
        except subprocess.TimeoutExpired:
            rc = 124
        hist.append(dict(try_=t, rc=rc, wall_s=round(time.time() - t0, 1)))
        if rc == 0:
            return hist
        if rc > 0 and rc not in RETRY_RC:
            raise RuntimeError(f'step failed rc={rc}: {cmd}')
    raise RuntimeError(f'step failed after {tries} tries (signals/timeouts/lock): {cmd} {hist}')


def run_signal_retry(cmd, tries=5, **kw):
    """subprocess.run, repeated only while the child dies on a signal (rc < 0; TF graph building segfaults at random)."""
    for _ in range(tries):
        p = subprocess.run(cmd, **kw)
        if p.returncode >= 0:
            return p
    return p
