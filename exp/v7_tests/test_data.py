"""G1 tests for the V7 data, backbone and extraction scripts (c1 PLAN §4.2-§4.6, §4.9, §4.12; FINAL_PLAN A6, A8, A11, A12).
U14, U15, S-1, S-2, S-3, T-P1 (+ choose rule, checkpoint reuse, freeze-age guard, pool overlap, static no-accuracy-print check;
S-6 joint reference only with V7_SLOW=1). Real root: names and 15-degree train XML only; no real image is opened.
S-3 and S-6 use the AKD1500 under v7_common.chip_lock(). Run: python exp/v7_tests/test_data.py [prefix ...]"""
import os, sys, json, time, shutil, tempfile, subprocess, builtins, io, re, glob
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP); sys.path.insert(0, HERE)
os.environ.update(CUDA_VISIBLE_DEVICES='-1', TF_USE_LEGACY_KERAS='1', TF_CPP_MIN_LOG_LEVEL='3')
import numpy as np
import v7_common as vc
import v7_data as vd
import v7_make_manifests as mm
import synth_atr as st
from harness import test, run_all, PY, Skip, evidence_out

C = vc.C
TMP = f'{vc.RUNS}/tmp'
EVID = f'{vc.REPO}/docs/paper/evidence/v7_feasibility'
SYN = f'{TMP}/synth_root'                                  # shared synthetic tree (S-1, S-6)
REQ_META = {'fold', 'seed', 'n_base', 'n_new', 'dim', 'ceil', 'W_vendor', 'base_types', 'new_types', 'passes', 'sha'}


def run(args, env=None, **kw):
    return subprocess.run([PY] + args, cwd=vc.REPO, env=env or vd.env(), capture_output=True, text=True, **kw)


def run_retry(args, tries=5, **kw):
    """Chip processes: retry only on a signal (rc < 0)."""
    for _ in range(tries):
        p = run(args, **kw)
        if p.returncode >= 0:
            return p
    return p


class OpenSpy:
    """Records every path opened through builtins.open / io.open / os.open / PIL.Image.open."""
    def __init__(self):
        from PIL import Image
        self.paths, self.images = [], []; self.Image = Image

    def __enter__(self):
        self.o = (builtins.open, io.open, os.open, self.Image.open)
        bo, oo, io_ = builtins.open, os.open, self.Image.open
        def b(f, *a, **k):
            self.paths.append(str(f)); return bo(f, *a, **k)
        def o(f, *a, **k):
            self.paths.append(str(f)); return oo(f, *a, **k)
        def im(f, *a, **k):
            self.images.append(str(f)); return io_(f, *a, **k)
        builtins.open = b; io.open = b; os.open = o; self.Image.open = im
        return self

    def __exit__(self, *e):
        builtins.open, io.open, os.open, self.Image.open = self.o


def synth_root():
    """Synthetic tree + its manifests (cached under runs_v7/tmp)."""
    if not os.path.exists(f'{SYN}/.ok'):
        shutil.rmtree(SYN, ignore_errors=True); st.make_tree(f'{SYN}/data'); mm.build(f'{SYN}/data', f'{SYN}/manifests')
        open(f'{SYN}/.ok', 'w').write('ok')
    return f'{SYN}/data', f'{SYN}/manifests'


# ------------------------------------------------------------------ U14
@test('U14 manifests: real root twice byte-identical; no .tif and no test XML opened; injected twins raise')
def u14():
    a, b = tempfile.mkdtemp(prefix='dataA_', dir=TMP), tempfile.mkdtemp(prefix='dataA_', dir=TMP)
    with OpenSpy() as spy:
        mm.build(vc.DATA_ROOT, a)
    mm.build(vc.DATA_ROOT, b)
    names = [f'EOC_f{f}.json' for f in range(8)] + ['JOINT.json']
    for n in names:
        assert open(f'{a}/{n}', 'rb').read() == open(f'{b}/{n}', 'rb').read(), n
    assert not spy.images, spy.images[:3]
    assert not [p for p in spy.paths if p.endswith('.tif')], 'a .tif was opened'
    bad = [p for p in spy.paths if p.endswith('.xml') and re.search(r'/test_(30|45)/', p)]
    assert not bad, bad[:3]
    xmls = [p for p in spy.paths if p.endswith('.xml')]
    assert xmls and all(f'/{vc.EOC}/train/' in p for p in xmls) and len(set(xmls)) == len(xmls)
    m = json.load(open(f'{a}/EOC_f0.json')); assert mm.validate(m, vc.DATA_ROOT)
    for c, e in m['classes'].items():
        if e['role'] == 'base':
            break
    import copy
    cases = []
    t = copy.deepcopy(m); t['classes'][c]['train'][0] = t['classes'][c]['val'][0]; cases.append(t)      # val file in train
    t = copy.deepcopy(m); az = vc.parse_name(t['classes'][c]['val'][0])[3]                               # same-pass twin
    twin = [n for n in vc.list_tifs(vc.DATA_ROOT, 'train', c) if vc.parse_name(n)[3] == az and n not in t['classes'][c]['val']]
    assert twin; t['classes'][c]['train'][0] = twin[0]; cases.append(t)
    t = copy.deepcopy(m); c2 = m['new_types'][0]; t['classes'][c2]['pool'][0] = t['classes'][c]['train'][0]          # cross-role
    t['classes'][c2]['pool_az'][0] = vc.parse_name(t['classes'][c]['train'][0])[3]; cases.append(t)
    for t in cases:
        t['files_sha'] = vd.files_sha(t['classes'])
        try:
            mm.validate(t); raise RuntimeError('twin not detected')
        except AssertionError:
            pass
    shutil.rmtree(a); shutil.rmtree(b)


# ------------------------------------------------------------------ U15
@test('U15 chunked uint8 prep: images and logits identical to the V6 float32 prep path (64 synthetic images)')
def u15():
    import pt_finetune_v7 as pf
    X = np.random.default_rng(15).integers(0, 256, (64, 128, 128, 1), dtype=np.uint8)
    A32 = vd.prep_v6(X); A8 = vd.prep_uint8(X, chunk=16)
    assert A32.dtype == np.float32 and A8.dtype == np.uint8 and np.array_equal(A32, A8.astype(np.float32))
    q, m, trunk = pf.build(C['N_BASE'], 0)
    l32, l8 = m.predict(A32, verbose=0, batch_size=32), m.predict(A8, verbose=0, batch_size=32)
    assert np.array_equal(l32, l8), float(np.abs(l32 - l8).max())
    assert np.array_equal(trunk.predict(A32, verbose=0), trunk.predict(A8, verbose=0))
    assert float(np.abs(l32).max()) > 0


# ------------------------------------------------------------------ S-1
@test('S-1 pipeline on a synthetic tree: counts/order equal the manifest; a 1-byte manifest change aborts; pixel twin aborts')
def s1():
    from PIL import Image
    root, mdir = synth_root(); m = json.load(open(f'{mdir}/EOC_f0.json'))
    st.fill(root, m)
    out = f'{TMP}/s1'; shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    man = f'{out}/manifests'; shutil.copytree(mdir, man)
    fz = st.write_freeze(f'{out}/FREEZE', [f'{man}/EOC_f0.json'])
    args = [f'{EXP}/atrnet_pipeline_v7.py', '0', '--root', root, '--freeze', fz, '--manifest-dir', man, '--out-root', out]
    p = run(args); assert p.returncode == 0, p.stderr[-2000:]
    z = np.load(f'{out}/EOC_f0/arrays.npz')
    assert sorted(z.files) == sorted('Xtr ytr tr_az Xva yva va_az Xnp ynp pool_az Xte yte Xte45 yte45'.split())
    want = dict(Xtr=5600, Xva=1400, Xnp=1000, Xte=16000, Xte45=16000)
    for k, n in want.items():
        assert z[k].shape == (n, 128, 128, 1) and z[k].dtype == np.uint8, (k, z[k].shape)
    for role, (kx, ky, kaz) in vd.ROLE_KEYS.items():
        rows = vd.role_paths(m, root, role); X = z[kx]
        assert z[ky].tolist() == [r[1] for r in rows]
        if kaz:
            assert z[kaz].tolist() == [vc.parse_name(r[2])[3] for r in rows]
        for i in range(len(rows)):
            assert np.array_equal(X[i, ..., 0], np.array(Image.open(rows[i][0]).convert('L'))), (role, i)
    assert z['ytr'].tolist() == sorted(z['ytr'].tolist()) and set(z['yte'].tolist()) == set(range(40)) and set(z['ynp'].tolist()) == set(range(5))
    meta = json.load(open(f'{out}/EOC_f0/arrays.meta.json')); assert meta['seed'] == vc.fold_seed(0) and meta['manifest_sha256']
    t_npz = os.path.getmtime(f'{out}/EOC_f0/arrays.npz')
    raw = open(f'{man}/EOC_f0.json', 'rb').read(); i = raw.index(b'.tif') - 1
    open(f'{man}/EOC_f0.json', 'wb').write(raw[:i] + bytes([raw[i] ^ 1]) + raw[i + 1:])                 # one byte, JSON stays valid
    p = run(args); assert p.returncode == 3 and 'hash mismatch' in p.stderr, (p.returncode, p.stderr[-500:])
    assert os.path.getmtime(f'{out}/EOC_f0/arrays.npz') == t_npz
    open(f'{man}/EOC_f0.json', 'wb').write(raw)
    c = m['base_types'][0]; src = f'{root}/{vc.EOC}/train/{c}/{m["classes"][c]["train"][0]}'
    dst = f'{root}/{vc.EOC}/test_30/{c}/{m["classes"][c]["test30"][0]}'; keep = open(dst, 'rb').read()
    shutil.copyfile(src, dst)
    try:
        p = run(args); assert p.returncode != 0 and 'pixel-identical' in p.stderr, (p.returncode, p.stderr[-500:])
    finally:
        open(dst, 'wb').write(keep)
    p = run([f'{EXP}/atrnet_pipeline_v7.py', '0', '--root', root, '--manifest-dir', man, '--base-only', '--out', f'{out}/pilot'])
    assert p.returncode == 0, (p.returncode, p.stdout[-500:], p.stderr[-1000:])
    zb = np.load(f'{out}/pilot/arrays.npz')
    assert sorted(zb.files) == sorted('Xtr ytr tr_az Xva yva va_az'.split()) and np.array_equal(zb['Xtr'], z['Xtr']) and np.array_equal(zb['Xva'], z['Xva'])
    p = run([f'{EXP}/atrnet_pipeline_v7.py', '0', '--root', root, '--manifest-dir', man, '--base-only', '--out', f'{out}/EOC_f0'])
    assert p.returncode != 0, 'base-only output into a fold directory accepted'


# ------------------------------------------------------------------ S-2 / A12
def synth_arrays(d, n_tr=32, n_va=4, seed=2):
    r = np.random.default_rng(seed); os.makedirs(d, exist_ok=True)
    arr = dict(Xtr=r.integers(0, 256, (35 * n_tr, 128, 128, 1), dtype=np.uint8), ytr=np.repeat(np.arange(35), n_tr).astype(np.int32),
               tr_az=r.choice(np.arange(0, 360, 5), 35 * n_tr).astype(np.int32),
               Xva=r.integers(0, 256, (35 * n_va, 128, 128, 1), dtype=np.uint8), yva=np.repeat(np.arange(35), n_va).astype(np.int32),
               va_az=r.choice(np.arange(0, 360, 5), 35 * n_va).astype(np.int32))
    vc.atomic_npz(f'{d}/arrays.npz', **arr); return arr


@test('S-2 two 1-epoch fine-tunes on 1,120 synthetic images complete; trunk SHA match recorded (not a gate); R12 no re-run')
def s2():
    base = f'{TMP}/s2'; shutil.rmtree(base, ignore_errors=True); res = {}
    for k in ('a', 'b'):
        synth_arrays(f'{base}/{k}')
        t0 = time.time(); p = run_retry([f'{EXP}/pt_finetune_v7.py', f'{base}/{k}', '--max-epochs', '1'])
        assert p.returncode == 0, p.stderr[-2000:]
        assert 'acc' not in p.stdout.lower(), p.stdout
        man = json.load(open(f'{base}/{k}/B1ft/manifest.json'))
        assert man['epochs'] == 1 and man['attempt'] >= 1 and os.path.exists(f'{base}/{k}/PREP_OK') and vc.validate_output(f'{base}/{k}/B1ft')
        res[k] = dict(attempts=man['attempt'], trunk_weights_sha256=man['trunk_weights_sha256'], trunk_file_sha256=man['trunk_file_sha256'],
                      s_per_epoch=man['s_per_epoch'], peak_rss_GB=man['peak_rss_GB'], wall_s=round(time.time() - t0, 1), threads=man['threads'])
    h5 = f'{base}/a/B1ft/model_quant_trunk.h5'; t5 = os.path.getmtime(h5)
    p = run([f'{EXP}/pt_finetune_v7.py', f'{base}/a', '--max-epochs', '1'])
    assert p.returncode == 0 and 'not re-run' in p.stdout and os.path.getmtime(h5) == t5
    out = dict(test='S-2', n_train=1120, n_train_aug=3360, epochs=1, TF_DETERMINISTIC_OPS='1', runs=res,
               trunk_weights_identical=res['a']['trunk_weights_sha256'] == res['b']['trunk_weights_sha256'],
               note='synthetic data; records whether CPU fine-tuning is deterministic (S17 disclosure); not a gate')
    vc.atomic_json(evidence_out(f'{EVID}/S2.json'), out)


def walk_keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k; yield from walk_keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk_keys(v)


@test('A12 pilot mode: only s/epoch, epochs, peak RSS (+context) written, nothing accuracy-like, no backbone saved')
def a12():
    d = tempfile.mkdtemp(prefix='v7pilot_test_', dir='/tmp'); arr_d = f'{TMP}/a12_arrays'; synth_arrays(arr_d, 8, 2)
    vc.atomic_json(f'{arr_d}/arrays.meta.json', dict(fold=0))
    try:
        p = run_retry([f'{EXP}/pt_finetune_v7.py', '--pilot-out', d, '--pilot-arrays', f'{arr_d}/arrays.npz', '--max-epochs', '2'])
        assert p.returncode == 0, p.stderr[-2000:]
        assert not re.search(r'acc|loss', p.stdout, re.I), p.stdout
        files = sorted(os.listdir(d)); assert files == ['pilot_finetune_f0.json'], files
        r = json.load(open(f'{d}/pilot_finetune_f0.json'))
        assert set(r) == {'s_per_epoch', 'epochs', 'peak_rss_GB', 'context'} and len(r['s_per_epoch']) == r['epochs'] <= 2
        txt = json.dumps(r).lower(); assert not any(w in txt for w in ('acc', 'loss', 'best', 'val_', 'history')), txt
        assert not glob.glob(f'{arr_d}/**/*.h5', recursive=True) and not glob.glob(f'{d}/**/*.h5', recursive=True)
        p = run([f'{EXP}/pt_finetune_v7.py', '--pilot-out', f'{TMP}/pilot_x', '--pilot-arrays', f'{arr_d}/arrays.npz', '--max-epochs', '1'])
        assert p.returncode != 0 and 'runs_v7' in p.stderr                    # pilot output under runs_v7 refused
    finally:
        shutil.rmtree(d, ignore_errors=True)


@test('B1 freeze-age guard: fixed "# frozen_at" time, not the freeze-file mtime; old backbone fails; no header fails')
def a12guard():
    import pt_finetune_v7 as pf
    from datetime import datetime, timezone
    assert pf.assert_backbones_after_freeze is vd.assert_backbones_after_freeze
    d = tempfile.mkdtemp(prefix='dataA_', dir=TMP); fz = f'{d}/FREEZE'; now = time.time()
    open(fz, 'w').write(f'# frozen_at {datetime.fromtimestamp(now, timezone.utc).isoformat()}\nabc  x.py\n')
    assert abs(vd.freeze_time(fz) - now) < 1e-3
    for f in (0, 1):
        os.makedirs(f'{d}/EOC_f{f}/B1ft'); open(f'{d}/EOC_f{f}/B1ft/model_quant_trunk.h5', 'w').write('x')
        os.utime(f'{d}/EOC_f{f}/B1ft/model_quant_trunk.h5', (now + 10, now + 10))
    os.makedirs(f'{d}/JOINT/B1ft'); open(f'{d}/JOINT/B1ft/model_quant_trunk.h5', 'w').write('x')
    os.utime(f'{d}/JOINT/B1ft/model_quant_trunk.h5', (now + 10, now + 10))
    assert len(vd.assert_backbones_after_freeze(d, fz)) == 3
    open(fz, 'a').write('def  y.py\n'); os.utime(fz, (now + 3600, now + 3600))       # a deviation bumps the mtime: still passes
    assert len(vd.assert_backbones_after_freeze(d, fz)) == 3
    os.utime(f'{d}/EOC_f1/B1ft/model_quant_trunk.h5', (now - 100, now - 100))
    try:
        vd.assert_backbones_after_freeze(d, fz); raise RuntimeError('old backbone accepted')
    except vc.FreezeError as e:
        assert 'EOC_f1' in str(e)
    for bad in ('abc  x.py\n', 'abc  x.py\n# frozen_at 2026-10-09T10:00:00Z\n'):     # no header; header not on line 1
        open(fz, 'w').write(bad)
        try:
            vd.freeze_time(fz); raise RuntimeError('accepted')
        except vc.FreezeError:
            pass
    try:
        vd.assert_backbones_after_freeze(d, f'{d}/none'); raise RuntimeError('missing freeze accepted')
    except (vc.FreezeError, FileNotFoundError):
        pass


@test('M2 fine-tune idempotent: complete B1ft/ without PREP_OK -> PREP_OK written from the manifest, no retraining')
def m2prep():
    d = tempfile.mkdtemp(prefix='dataA_', dir=TMP); os.makedirs(f'{d}/B1ft')
    open(f'{d}/B1ft/model_quant_trunk.h5', 'w').write('x'); h5t = os.path.getmtime(f'{d}/B1ft/model_quant_trunk.h5')
    vc.atomic_json(f'{d}/B1ft/manifest.json', dict(trunk_weights_sha256='ab' * 32))
    t0 = time.time(); p = run([f'{EXP}/pt_finetune_v7.py', d]); assert p.returncode == 0, p.stderr[-800:]
    assert open(f'{d}/PREP_OK').read().strip() == 'ab' * 32 and 'not re-run' in p.stdout
    assert os.path.getmtime(f'{d}/B1ft/model_quant_trunk.h5') == h5t and not os.path.exists(f'{d}/B1ft.attempts.json')
    assert time.time() - t0 < 30


@test('M4 run_step: rc 75 (chip lock held) and signals are retried; rc 1 raises at once')
def m4step():
    d = tempfile.mkdtemp(prefix='dataA_', dir=TMP); cnt = f'{d}/n'
    code = f"import os,sys; n=int(open({cnt!r}).read()) if os.path.exists({cnt!r}) else 0; open({cnt!r},'w').write(str(n+1)); " \
           f"sys.exit(75 if n == 0 else (os.kill(os.getpid(), 11) if n == 1 else 0))"
    h = vd.run_step(['-c', code], tries=5); assert [x['rc'] for x in h] == [75, -11, 0], h
    try:
        vd.run_step(['-c', 'import sys; sys.exit(1)'], tries=5); raise AssertionError('rc 1 retried or accepted')
    except RuntimeError as e:
        assert 'rc=1' in str(e)


@test('M5 --require-freeze: every step script refuses to run without a valid freeze (before any work)')
def m5():
    assert not os.path.exists(vc.FREEZE_FILE), 'pre-freeze test'
    d = tempfile.mkdtemp(prefix='dataA_', dir=TMP)
    cmds = [[f'{EXP}/pt_finetune_v7.py', d, '--require-freeze'],
            [f'{EXP}/extract_features_v7.py', d, '--train-only', '--ceil', '0.5', '--out', f'{d}/o.json', '--require-freeze'],
            [f'{EXP}/extract_features_v7.py', '--choose', d, '--require-freeze'],
            [f'{EXP}/extract_features_v7.py', d, '--clite', f'{d}/c.json', '--out', f'{d}/f.npz', '--require-freeze'],
            [f'{EXP}/extract_continuous_v7.py', d, '--out', f'{d}/c.npz', '--require-freeze'],
            [f'{EXP}/v7_joint_reference.py', '--root', d, '--out-root', d, '--require-freeze']]
    for c in cmds:
        p = run(c); assert p.returncode != 0 and 'FreezeError' in p.stderr, (c, p.returncode, p.stderr[-300:])
    assert sorted(os.listdir(d)) == [], os.listdir(d)


@test('m6 full extraction refuses a clite_choice.json made with another model (before the chip lock)')
def m6full():
    d = tempfile.mkdtemp(prefix='dataA_', dir=TMP); os.makedirs(f'{d}/B1ft'); open(f'{d}/B1ft/model_quant_trunk.h5', 'w').write('x')
    vc.atomic_npz(f'{d}/arrays.npz', ytr=np.zeros(3, np.int32))
    vc.atomic_json(f'{d}/arrays.meta.json', dict(kind='fold', fold=0, seed=vc.fold_seed(0), base_types=[], new_types=[]))
    vc.atomic_json(f'{d}/c.json', dict(chosen_ceil=0.5, model_sha256='0' * 64, seed=vc.fold_seed(0)))
    p = run([f'{EXP}/extract_features_v7.py', d, '--clite', f'{d}/c.json', '--out', f'{d}/feat/f.npz'], env=dict(vd.env(), V7_CHIP_WAIT='0'))
    assert p.returncode == 1 and 'another model' in p.stderr, (p.returncode, p.stderr[-400:])


@test('m2 pre-freeze pixel-duplicate check over drawn 15-degree files: clean tree ok; an injected copy is found')
def m2dups():
    root, mdir = synth_root(); T = st.types()[:2]
    D = mm.draws(root, st.types()); st.fill(root, dict(classes={c: {r: D[c][r] for r in ('train', 'val', 'pool')} for c in T}))
    r = mm.pixel_dups(root, T)
    assert r['ok'] and r['n_files_hashed'] == len({n for c in T for k in ('train', 'val', 'pool') for n in D[c][k]})
    src = f'{root}/{vc.EOC}/train/{T[0]}/{D[T[0]]["train"][0]}'; dst = f'{root}/{vc.EOC}/train/{T[1]}/{D[T[1]]["val"][0]}'
    keep = open(dst, 'rb').read(); shutil.copyfile(src, dst)
    try:
        r = mm.pixel_dups(root, T)
        assert not r['ok'] and r['n_duplicate_groups'] == 1 and r['n_cross_type_groups'] == 1 and r['n_train_val_groups'] == 1, r
    finally:
        open(dst, 'wb').write(keep)
    with OpenSpy() as spy:
        mm.pixel_dups(root, T[:1])
    assert all(f'/{vc.EOC}/train/' in p for p in spy.images) and spy.images


# ------------------------------------------------------------------ S-3 (real chip)
def vendor_trunk(d):
    """A synthetic trunk: the vendor model cut at spike_generator/relu (no fine-tune), saved like pt_finetune_v7."""
    if not os.path.exists(f'{d}/model_quant_trunk.h5'):
        p = run_retry(['-c', f'''import sys; sys.path.insert(0, {EXP!r})
import pt_finetune_v7 as pf, v7_common as vc, os
q, m, trunk = pf.build(35, 0); os.makedirs({d!r}, exist_ok=True); trunk.save({d!r} + "/model_quant_trunk.h5")
vc.atomic_json({d!r} + "/manifest.json", dict(synthetic=True))'''])
        assert p.returncode == 0, p.stderr[-1500:]
    return d


def small_fold(d, seed=3):
    r = np.random.default_rng(seed); os.makedirs(d, exist_ok=True)
    img = lambda n: r.integers(0, 256, (n, 128, 128, 1), dtype=np.uint8)
    az = lambda n: r.choice(np.arange(0, 360, 5), n).astype(np.int32)
    arr = dict(Xtr=img(350), ytr=np.repeat(np.arange(35), 10).astype(np.int32), tr_az=az(350),
               Xva=img(70), yva=np.repeat(np.arange(35), 2).astype(np.int32), va_az=az(70),
               Xnp=img(20), ynp=np.repeat(np.arange(5), 4).astype(np.int32), pool_az=az(20),
               Xte=img(80), yte=np.repeat(np.arange(40), 2).astype(np.int32), Xte45=img(80), yte45=np.repeat(np.arange(40), 2).astype(np.int32))
    vc.atomic_npz(f'{d}/arrays.npz', **arr)
    vc.atomic_json(f'{d}/arrays.meta.json', dict(kind='fold', fold=0, seed=vc.fold_seed(0), base_types=[f'B{i}' for i in range(35)],
                                                  new_types=[f'N{i}' for i in range(5)], npz_sha256=vc.sha256_file(f'{d}/arrays.npz')))
    return arr


@test('S-3 extraction on a small synthetic fold through the real chip: occ grid, choose, full features, continuous; shapes, binary, passes')
def s3():
    base = f'{TMP}/s3'; rd = f'{base}/EOC_f0'; shutil.rmtree(rd, ignore_errors=True)
    arr = small_fold(rd); vendor_trunk(f'{base}/trunk'); shutil.copytree(f'{base}/trunk', f'{rd}/B1ft')
    ext = f'{EXP}/extract_features_v7.py'; logs = []
    for c in C['CEIL_GRID']:
        p = run_retry([ext, rd, '--train-only', '--ceil', str(c), '--occ-subset', '3', '--out', f'{rd}/occ/occ_{c}.json']); logs.append(p.stdout)
        assert p.returncode == 0, p.stderr[-2000:]
        o = json.load(open(f'{rd}/occ/occ_{c}.json'))
        assert o['passes'] == [2] and o['n'] == 105 and o['dim'] == 2048 and 0 <= o['A8']['exp'] <= 1 and o['A8']['n_val'] == 70
    p = run([ext, '--choose', f'{rd}/occ']); assert p.returncode == 0, p.stderr
    ch = json.load(open(f'{rd}/occ/clite_choice.json')); occ = {float(k): v for k, v in ch['occupancy'].items()}
    best = min(occ, key=lambda c: (abs(occ[c] - 0.17), c)); assert ch['chosen_ceil'] == best and set(ch['A8_ncm_base_val']) == {'chosen', '1.0'}
    p = run_retry([ext, rd, '--clite', f'{rd}/occ/clite_choice.json', '--out', f'{rd}/feat/f_clite.npz']); logs.append(p.stdout)
    assert p.returncode == 0, p.stderr[-2000:]
    z = np.load(f'{rd}/feat/f_clite.npz'); meta = json.load(open(f'{rd}/feat/f_clite.json'))
    D = z['Ftr'].shape[1]
    shapes = dict(Ftr=(350, D), Fva=(70, D), Fnp=(20, D), Fnp_aug=(20, 4, D), Fte=(80, D), Fte45=(80, D))
    for k, s in shapes.items():
        assert z[k].shape == s and z[k].dtype == np.uint8 and set(np.unique(z[k]).tolist()) <= {0, 1}, (k, z[k].shape)
    for k in ('ytr', 'tr_az', 'yva', 'va_az', 'ynp', 'pool_az', 'yte', 'yte45'):
        assert np.array_equal(z[k], arr[k]), k
    assert REQ_META <= set(meta), REQ_META - set(meta)
    assert meta['passes'] == [2] and meta['fold'] == 0 and meta['seed'] == vc.fold_seed(0) and meta['n_base'] == 35 and meta['n_new'] == 5
    assert meta['W_vendor'] == vc.vendor_w(z['Ftr']) and meta['ceil'] == ch['chosen_ceil'] and meta['dim'] == D == 2048
    assert all(meta['sha'][k] == vc.sha_array(z[k]) for k in z.files)
    assert not glob.glob(f'{rd}/feat/.part_*')
    assert meta['model_sha256'] == ch['model_sha256'] == vc.sha256_file(f'{rd}/B1ft/model_quant_trunk.h5') and meta['clite_chosen_ceil'] == meta['ceil']
    assert meta['base_types'] == [f'B{i}' for i in range(35)] and meta['new_types'] == [f'N{i}' for i in range(5)]
    p = run_retry([f'{EXP}/extract_continuous_v7.py', rd, '--out', f'{rd}/feat/c_cont.npz']); assert p.returncode == 0, p.stderr[-2000:]
    cz = np.load(f'{rd}/feat/c_cont.npz')
    for k, kf in (('Ctr', 'Ftr'), ('Cva', 'Fva'), ('Cnp', 'Fnp'), ('Cnp_aug', 'Fnp_aug'), ('Cte', 'Fte'), ('Cte45', 'Fte45')):
        assert cz[k].shape == z[kf].shape and cz[k].dtype == np.float16, k
    agree = float(((cz['Ctr'].astype(np.float32) > meta['ceil'] / 2) == z['Ftr'].astype(bool)).mean())
    vc.atomic_json(f'{TMP}/s3/s3_result.json', dict(bit_agreement_cont_vs_chip_Ftr=agree, chosen_ceil=meta['ceil']))
    assert agree > 0.95, agree                                  # sanity only; F8 is the measurement
    assert not any(re.search(r'\bacc', l, re.I) for l in logs)


@test('extract part checkpoint: reused when the key matches, recomputed otherwise')
def parts():
    import extract_features_v7 as ef
    d = tempfile.mkdtemp(prefix='dataA_', dir=TMP); calls = []
    f = lambda: (calls.append(1), np.ones((3, 4), np.uint8))[1]
    a = ef.part(d, 'Ftr', 'k1', f); b = ef.part(d, 'Ftr', 'k1', f); c = ef.part(d, 'Ftr', 'k2', f)
    assert len(calls) == 2 and np.array_equal(a, b) and np.array_equal(a, c)


@test('A11.7/m6 choose: all 5 grid files required, one model; closest to 0.17; tie -> smaller ceiling')
def choose():
    import extract_features_v7 as ef
    d = tempfile.mkdtemp(prefix='dataA_', dir=TMP)
    occ = {0.125: 0.30, 0.25: 0.19, 0.5: 0.15, 0.75: 0.10, 1.0: 0.05}
    for c, o in occ.items():
        vc.atomic_json(f'{d}/occ_{c}.json', dict(ceil=c, occupancy_train=o, A8=dict(exp=0.0), model_sha256='m1', seed=20270,
                                                 n_per_class=50, subset_sha='s'))
    r = ef.choose(d); assert r['chosen_ceil'] == 0.25 and r['model_sha256'] == 'm1'   # |0.19-0.17| = |0.15-0.17| -> smaller
    z = json.load(open(f'{d}/occ_1.0.json')); z['model_sha256'] = 'm2'; vc.atomic_json(f'{d}/occ_1.0.json', z)
    try:
        ef.choose(d); raise RuntimeError('mixed models accepted')
    except AssertionError as e:
        assert 'model_sha256' in str(e)
    os.unlink(f'{d}/occ_0.75.json')
    try:
        ef.choose(d); raise RuntimeError('missing grid file accepted')
    except AssertionError:
        pass


# ------------------------------------------------------------------ T-P1 (A6)
@test('T-P1 real root before the freeze: test_30/test_45 loads raise, the pipeline exits != 0, zero images opened')
def tp1():
    assert not os.path.exists(vc.FREEZE_FILE), 'freeze file exists: T-P1 is a pre-freeze test'
    import atrnet_pipeline_v7 as ap_
    mdir = tempfile.mkdtemp(prefix='dataA_', dir=TMP); mm.build(vc.DATA_ROOT, mdir); m = json.load(open(f'{mdir}/EOC_f0.json'))
    c = m['base_types'][0]
    t30 = f'{vc.DATA_ROOT}/{vc.EOC}/test_30/{c}/{m["classes"][c]["test30"][0]}'
    t45 = f'{vc.DATA_ROOT}/{vc.EOC}/test_45/{c}/{m["classes"][c]["test45"][0]}'
    with OpenSpy() as spy:
        for p in (t30, t45):
            vc._FROZEN_OK = None
            try:
                vc.load_image(p); raise RuntimeError('test image loaded before the freeze')
            except vc.FreezeError:
                pass
        vc._FROZEN_OK = None
        try:
            vd.load_roles(m, vc.DATA_ROOT, ('test30',)); raise RuntimeError('loader accepted a test role')
        except vc.FreezeError:
            pass
        for fold in ('0', 'joint'):
            try:
                ap_.main([fold, '--manifest-dir', mdir, '--out-root', mdir]); raise RuntimeError('pipeline ran before the freeze')
            except vc.FreezeError:
                pass
        try:
            ap_.main(['0', '--manifest-dir', mdir, '--out-root', mdir, '--freeze', f'{mdir}/EOC_f0.json'])
            raise RuntimeError('foreign freeze file accepted on the real root')
        except vc.FreezeError:
            pass
    assert not spy.images, spy.images[:3]
    assert not [p for p in spy.paths if p.endswith('.tif')]
    assert not glob.glob(f'{mdir}/EOC_f*/arrays.npz') and not glob.glob(f'{mdir}/JOINT/arrays.npz')
    trace = f'{mdir}/strace.txt'
    p = subprocess.run(['strace', '-f', '-e', 'trace=openat,open', '-o', trace, PY, f'{EXP}/atrnet_pipeline_v7.py', '0', '--manifest-dir', mdir,
                        '--out-root', mdir], cwd=vc.REPO, env=vd.env(), capture_output=True, text=True)
    assert p.returncode == 3 and 'FREEZE CHECK FAILED' in p.stderr, (p.returncode, p.stderr[-500:])
    opened = open(trace).read()
    assert '.tif' not in opened and not re.search(r'test_(30|45)/', opened), [l for l in opened.splitlines() if '.tif' in l][:3]


# ------------------------------------------------------------------ pool overlap, static check
@test('pool overlap (names only): per-role counts sum to manifest sizes; no earlier manifest lists a test_45 file')
def pool():
    mdir = tempfile.mkdtemp(prefix='dataA_', dir=TMP); mm.build(vc.DATA_ROOT, mdir); out = f'{mdir}/po.json'
    p = run([f'{EXP}/v7_pool_overlap.py', '--manifest-dir', mdir, '--out', out]); assert p.returncode == 0, p.stderr[-1500:]
    r = json.load(open(out))
    exp_u = dict(train=40 * 160, val=40 * 40, pool=40 * 200, test30=40 * 400, test45=40 * 400)
    assert r['v7_unique'] == exp_u, r['v7_unique']
    assert r['v7_listed'] == dict(train=8 * 35 * 160, val=8 * 35 * 40, pool=8 * 5 * 200, test30=8 * 16000, test45=8 * 16000)
    for role, d in r['by_role'].items():
        for v in ('V4', 'V5', 'V6', 'V4_SOC', 'V6_SOC', 'any_prior'):
            assert d[v]['in_any'] + d[v]['new'] == r['v7_unique'][role], (role, v)
            if v != 'any_prior':
                assert d[v]['in_trainside'] <= d[v]['in_any'] and d[v]['in_test'] <= d[v]['in_any']
    for v in ('V4', 'V5', 'V6'):                                 # EOC runs never used a test_45 file
        assert r['by_role']['test45'][v]['in_any'] == 0, v
    t = r['test45_fresh']; assert t['n_manifests_checked'] > 0 and t['ok_eoc'], t['eoc_manifests_listing_test45']


MINE = ['v7_data.py', 'v7_make_manifests.py', 'atrnet_pipeline_v7.py', 'pt_finetune_v7.py', 'extract_features_v7.py',
        'extract_continuous_v7.py', 'v7_joint_reference.py', 'v7_pool_overlap.py']


@test('static: no print of an accuracy-like quantity in the G1 data scripts')
def static():
    for f in MINE + [f'v7_feasibility/{n}' for n in ('f6p_prep.py', 'f7_extract_crash.py', 'f8_quantiser.py')]:
        p = f'{EXP}/{f}'
        if not os.path.exists(p):
            continue
        for i, line in enumerate(open(p), 1):
            if 'print(' in line:
                assert not re.search(r"acc|\['exp'\]|\"exp\"|A8|ncm|val_|history|head=", line, re.I), f'{f}:{i}: {line.strip()}'


# ------------------------------------------------------------------ S-6 (slow; V7_SLOW=1)
@test('S-6 joint reference on the synthetic tree (1 epoch, real chip): completes; slices partition the 40 classes')
def s6():
    if os.environ.get('V7_SLOW') != '1':
        raise Skip('set V7_SLOW=1')
    root, mdir = synth_root(); jm = json.load(open(f'{mdir}/JOINT.json')); st.fill(root, jm)
    out = f'{TMP}/s6'; os.makedirs(out, exist_ok=True)
    fz = st.write_freeze(f'{out}/FREEZE', [f'{mdir}/JOINT.json'])
    p = run([f'{EXP}/v7_joint_reference.py', '--root', root, '--freeze', fz, '--manifest-dir', mdir, '--out-root', out,
             '--max-epochs', '1', '--occ-subset', '5'])
    assert p.returncode == 0, p.stderr[-3000:]
    assert not re.search(r'acc', p.stdout, re.I)
    r = json.load(open(f'{out}/JOINT/joint_reference.json'))
    ids = sorted(i for s in r['folds'].values() for i in s['new_ids']); assert ids == list(range(40))
    for s in r['folds'].values():
        assert s['head']['new']['n'] == 2000 and s['head']['base']['n'] == 14000 and 'HA' in s['ncm_binary']


if __name__ == '__main__':
    sys.exit(run_all(globals(), only=sys.argv[1:] or None))
