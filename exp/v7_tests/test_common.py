"""Unit tests U1-U13 (+ A2 S5a-boundedness, draw_class on real names) for exp/v7_common.py.
Names only on the real data root: no image is opened. Run: python exp/v7_tests/test_common.py"""
import os, sys, time, math, json, subprocess, tempfile, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP); sys.path.insert(0, HERE)
import numpy as np
import v7_common as vc
from harness import test, run_all, PY

C = vc.C
G = vc.groups()
TYPES = sorted(sum(G, []))


@test('U1 parse_name / circ on real training names (40 types)')
def u1():
    n = 0
    for c in TYPES:
        for f in vc.list_tifs(vc.DATA_ROOT, 'train', c)[:25]:
            b, p, dep, az, i = vc.parse_name(f)
            assert f == f'{b}_{p}_{dep}_{az}_{i}.tif' and dep == 15 and az % 5 == 0, f
            n += 1
    assert n == 1000, n
    assert vc.circ(355, 5) == 10 and vc.circ(0, 180) == 180 and vc.circ(10, 10) == 0 and vc.circ(90, 300) == 150


@test('U1b groups() equal V6 manifests')
def u1b():
    for f in range(8):
        m = json.load(open(f'{vc.REPO}/runs_v6/atr/EOC_f{f}/manifest.json'))
        assert m['config']['unknown'] == G[f], f
        base, new = vc.fold_roles(f, G)
        assert new == G[f] and len(set(base) | set(new)) == 40


@test('U2 shots: file mode equals novel_data.shots; seq_order equals V6; acq rules on real pools; adversarial pool raises')
def u2():
    import novel_data as nd
    r = np.random.default_rng(0)
    for _ in range(100):
        ynp = np.repeat(np.arange(5), 200); seed, rep, K = int(r.integers(1e6)), int(r.integers(30)), int(r.choice([1, 5, 10]))
        assert vc.shots_file(ynp, seed, rep, K) == nd.shots(ynp, seed, rep, K)
        assert vc.seq_order(seed, rep) == nd.seq_order(seed, rep)
    # acq on the real fold pools (names only)
    for f in range(8):
        base, new = vc.fold_roles(f, G); pool_az, ynp = [], []
        for j, c in enumerate(new):
            d = vc.draw_class(TYPES.index(c), vc.list_tifs(vc.DATA_ROOT, 'train', c), vc.list_tifs(vc.DATA_ROOT, 'test_30', c),
                              vc.list_tifs(vc.DATA_ROOT, 'test_45', c))
            pool_az += d['pool_az']; ynp += [j] * len(d['pool'])
        ynp = np.array(ynp); pool_az = np.array(pool_az); seed = vc.fold_seed(f)
        for rep in range(30):
            for K in (1, 5, 10):
                s1 = vc.shots_acq(ynp, pool_az, seed, rep, K); s2 = vc.shots_acq(ynp, pool_az, seed, rep, K)
                assert s1 == s2
                for c, ix in s1.items():
                    assert len(ix) == K and all(ynp[i] == c for i in ix)
                    az = [int(pool_az[i]) for i in ix]
                    assert len(set(az)) == K
                    assert all(vc.circ(a, b) >= 10 for a, b in itertools.combinations(az, 2))
    # adversarial: 9 azimuths 10 deg apart cannot give K = 10
    ynp = np.zeros(90, int); paz = np.repeat(np.arange(0, 90, 10), 10)
    try:
        vc.shots_acq(ynp, paz, 1, 0, 10); raise AssertionError('no raise')
    except RuntimeError:
        pass
    # adjacent grid azimuths (5 deg apart) are never both chosen
    paz = np.repeat(np.arange(0, 360, 5), 3); ynp = np.zeros(len(paz), int)
    for rep in range(200):
        az = [int(paz[i]) for i in vc.shots_acq(ynp, paz, 7, rep, 10)[0]]
        assert all(vc.circ(a, b) >= 10 for a, b in itertools.combinations(az, 2))


@test('U3 potentials: float32 BLAS equals int64 matmul; dtype guard; speed')
def u3():
    r = np.random.default_rng(1)
    for W in (30, 417, 2048):
        F = (r.random((2000, 2048)) < 0.17).astype(np.uint8)
        Wt = np.zeros((2048, 64), np.int8)
        for u in range(64): Wt[r.choice(2048, W, replace=False), u] = 1
        assert np.array_equal(vc.potentials(F, Wt), F.astype(np.int64) @ Wt.astype(np.int64))
    F = np.ones((3, 2048), np.uint8); Wt = np.ones((2048, 2), np.uint8)
    assert vc.potentials(F, Wt).max() == 2048            # uint8 @ uint8 would wrap to 0
    assert (F @ Wt).max() != 2048                         # documents the wrap the function avoids
    for bad in (F.astype(np.float32),):
        try:
            vc.potentials(bad, Wt); raise AssertionError('float input accepted')
        except AssertionError as e:
            assert 'binary integer' in str(e), e
    F = (r.random((16000, 2048)) < 0.17).astype(np.uint8); Wt = (r.random((2048, 400)) < 0.03).astype(np.int8)
    t0 = time.perf_counter(); vc.potentials(F, Wt); dt = time.perf_counter() - t0
    assert dt < 1.0, dt


@test('U4 seeded_init: W ones per column, deterministic, bit agreement')
def u4():
    for W in (30, 417):
        a = vc.seeded_init(2048, 400, W, np.random.default_rng([1, 2])); b = vc.seeded_init(2048, 400, W, np.random.default_rng([1, 2]))
        c = vc.seeded_init(2048, 400, W, np.random.default_rng([1, 3]))
        assert a.shape == (1, 1, 2048, 400) and a.dtype == np.int8
        assert np.all(a.reshape(2048, 400).sum(0) == W) and np.array_equal(a, b)
        p = W / 2048; exp = 1 - 2 * p * (1 - p)
        assert abs((a == c).mean() - exp) < 0.005, ((a == c).mean(), exp)


@test('U5 group_scores: hand example, unseen never wins, masked class with no trained unit never wins')
def u5():
    P = np.array([[1, 5, 2, 2, 9, 0], [3, 3, 4, 0, 0, 0]])     # NC 3, NPC 2
    S = vc.group_scores(P, 3, 2, seen=[0, 1, 2])
    assert S.tolist() == [[5, 2, 9], [3, 4, 0]]
    S = vc.group_scores(P, 3, 2, seen=[0, 1])
    assert np.isneginf(S[:, 2]).all() and S.argmax(1).tolist() == [0, 1]
    tr = np.array([1, 0, 1, 1, 0, 0], bool)
    S = vc.group_scores(P, 3, 2, seen=[0, 1, 2], trained=tr)
    assert S[0].tolist() == [1, 2, -np.inf] and S[1].tolist() == [3, 4, -np.inf]


@test('U6 streams: evaluation consumes no randomness; streams independent of each other')
def u6():
    seed = 20270
    ref = [vc.presentation(np.arange(25), True, vc.present_stream(seed, 3, 5, 'step', 0), 4),
           vc.seeded_init(64, 8, 5, vc.init_stream(seed, 3, 5, 'step')).tobytes(), vc.seq_order(seed, 3)]
    orig = np.random.default_rng
    def boom(*a, **k): raise AssertionError('evaluate used an RNG')
    S = np.random.default_rng(0).integers(0, 3, (200, 10)).astype(np.float32); y = np.repeat(np.arange(10), 20)
    np.random.default_rng = boom
    try:
        vc.evaluate(S, y, list(range(10)), list(range(7)), [7, 8, 9], device=S, full_conf=True)
    finally:
        np.random.default_rng = orig
    _ = [vc.stream(n, seed, 1, 2).random(100) for n in ('copies', 'pseudo', 'occ', 'ranpac', 'multiproto')]
    now = [vc.presentation(np.arange(25), True, vc.present_stream(seed, 3, 5, 'step', 0), 4),
           vc.seeded_init(64, 8, 5, vc.init_stream(seed, 3, 5, 'step')).tobytes(), vc.seq_order(seed, 3)]
    assert ref == now
    assert vc.presentation(np.arange(25), True, vc.present_stream(seed, 3, 5, 'step', 0), 4) != \
        vc.presentation(np.arange(25), True, vc.present_stream(seed, 3, 5, 'seq', 0), 4)
    items = vc.presentation(np.arange(25), True, vc.present_stream(seed, 0, 5, 'step', 0), 4)
    assert sorted(items) == sorted([(i, -1) for i in range(25)] + [(i, j) for i in range(25) for j in range(4)])


@test('U7 evaluate: exact tie credit = Monte Carlo; all-tied row; device argmax; per-class weighting; HA')
def u7():
    r = np.random.default_rng(1); S = r.integers(60, 63, (4000, 12)).astype(np.float32); y = r.integers(0, 12, 4000)
    base, new = list(range(9)), [9, 10, 11]
    e = vc.evaluate(S, y, list(range(12)), base, new, device=S)
    ism = S == S.max(1, keepdims=True)
    mc = np.mean([((r.random(S.shape) * ism).argmax(1) == y).mean() for _ in range(3000)])
    assert abs(e['all']['exp'] - mc) < 1e-3, (e['all']['exp'], mc)
    assert e['all']['device'] == float((S.argmax(1) == y).mean())
    w = sum(e['per_class'][str(c)] * (y == c).sum() for c in range(12)) / len(y)
    assert abs(w - e['all']['exp']) < 1e-12
    b, n = e['base']['exp'], e['new']['exp']; assert abs(e['HA']['exp'] - 2 * b * n / (b + n)) < 1e-12
    Z = np.zeros((10, 12), np.float32); e2 = vc.evaluate(Z, np.arange(10), list(range(12)), base, new)
    assert abs(e2['all']['exp'] - 1 / 12) < 1e-9
    # unseen classes ignored: column 11 huge but unseen
    S3 = np.zeros((3, 12), np.float32); S3[:, 11] = 100; S3[0, 0] = 1
    e3 = vc.evaluate(S3, np.array([0, 1, 11]), list(range(11)), base, [9, 10])
    assert e3['all']['n'] == 2 and abs(e3['all']['exp'] - (1 + 1 / 11) / 2) < 1e-12
    # masked all -inf row is flagged and gets uniform credit
    S4 = np.full((2, 12), -np.inf, np.float32); S4[1, 3] = 1
    e4 = vc.evaluate(S4, np.array([3, 3]), list(range(12)), base, new)
    assert e4['n_all_neginf_rows'] == 1 and abs(e4['all']['exp'] - (1 / 12 + 1) / 2) < 1e-9
    # confusion rows sum to 1
    e5 = vc.evaluate(S, y, list(range(12)), base, new, full_conf=True)
    assert np.allclose(np.array(e5['confusion']).sum(1), 1, atol=1e-5)
    assert abs(e5['new_to_base_mass'] + e5['new_to_new_mass'] - 1) < 1e-6


def grid_set(a, b, rho0, level):
    t = vc.tcrit(level, len(a) - 1); k = math.sqrt(vc.corr_factor(len(a), rho0))
    rs = np.linspace(-3, 4, 70001)
    d = a[None, :] - rs[:, None] * b[None, :]
    T = d.mean(1) / (d.std(1, ddof=1) * k)
    ok = np.abs(T) <= t
    return rs[ok]


@test('U8 fieller: constant-b known answer; equals grid root search; size at theta = r0')
def u8():
    a = np.array([4., 5, 6, 5, 4, 6, 5, 5]); b = np.full(8, 10.)
    f = vc.fieller(a, b)
    half = vc.tcrit(0.95, 7) * a.std(ddof=1) * math.sqrt(vc.corr_factor(8, 0.125)) / 10
    assert abs(f['LB'] - (0.5 - half)) < 1e-12 and abs(f['UB'] - (0.5 + half)) < 1e-12
    r = np.random.default_rng(5); worst = 0; nb = 0
    for _ in range(3000):
        bb = 15 + 5 * r.standard_normal(8); aa = 0.9 * bb + 3 * r.standard_normal(8)
        f = vc.fieller(aa, bb); g = grid_set(aa, bb, 0.125, 0.95)
        if f['kind'] == 'bounded' and len(g) and g.min() > -2.99 and g.max() < 3.99:
            worst = max(worst, abs(g.min() - f['LB']), abs(g.max() - f['UB'])); nb += 1
    assert nb > 2500 and worst < 1e-3, (nb, worst)
    # size: theta = 0.8, rho_true = rho0 = 0.125 (equicorrelated folds); P(LB > 0.8) in [0.020, 0.030]
    r = np.random.default_rng(6); rej = 0; N = 20000
    for _ in range(N):
        z = math.sqrt(0.125) * r.standard_normal() + math.sqrt(0.875) * r.standard_normal(8)
        zb = math.sqrt(0.125) * r.standard_normal() + math.sqrt(0.875) * r.standard_normal(8)
        bb = 17.5 + 4 * zb; aa = 0.8 * bb + 2.5 * z
        rej += vc.fieller(aa, bb)['LB'] > 0.8
    assert 0.020 <= rej / N <= 0.030, rej / N


@test('A2 S5a implies a bounded Fieller set (1e5 studies); the implication fails with an uncorrected SE')
def a2():
    r = np.random.default_rng(7); bad_corr = bad_unc = n_unc = 0
    t = vc.tcrit(0.95, 7)
    for _ in range(100000):
        bb = r.uniform(5, 20) + r.uniform(1, 12) * r.standard_normal(8); aa = r.uniform(0, 1.2) * bb + r.uniform(0.5, 6) * r.standard_normal(8)
        if vc.s5a(bb)['LB'] > 0 and vc.fieller(aa, bb)['kind'] != 'bounded':
            bad_corr += 1
        if bb.mean() - t * bb.std(ddof=1) / math.sqrt(8) > 0:
            n_unc += 1; bad_unc += vc.fieller(aa, bb)['kind'] != 'bounded'
    assert bad_corr == 0 and bad_unc > 0, (bad_corr, bad_unc, n_unc)


@test('U9 region map: one case per region, HA edge cases, partition on a grid')
def u9():
    B = lambda lb, ub: dict(kind='bounded', LB=lb, UB=ub)
    ok, no = B(0.85, 1.2), B(0.7, 1.1)
    cases = [((B(1.05, 1.3), ok, True), 'S'), ((B(0.85, 1.2), ok, True), 'A'), ((B(0.85, 0.95), ok, True), 'B'),
             ((B(0.5, 0.75), ok, True), 'C'), ((B(0.7, 0.9), ok, True), 'D'), ((B(0.7, 1.1), ok, True), 'E'),
             ((B(0.85, 1.2), ok, False), 'NL'), ((dict(kind='unbounded', LB=-math.inf, UB=math.inf), ok, True), 'E'),
             ((B(1.05, 1.3), no, True), 'E'), ((B(0.85, 1.2), no, True), 'E'), ((B(0.85, 0.95), no, True), 'D'),
             ((B(0.5, 0.75), no, True), 'C'), ((B(0.7, 0.8), ok, True), 'D'), ((B(0.85, 0.95), dict(kind='two-ray', LB=-math.inf, UB=math.inf), True), 'D')]
    for (n, h, s), want in cases:
        assert vc.region(n, h, s) == want, (n, h, s, vc.region(n, h, s), want)
    for lb in np.linspace(0, 1.5, 61):
        for ub in np.linspace(0, 1.5, 61):
            if ub < lb: continue
            for h in (ok, no):
                assert vc.region(B(lb, ub), h, True) in 'SABCDE'


WRITER = r'''
import sys, numpy as np; sys.path.insert(0, %r); import v7_common as vc
vc.atomic_npz(sys.argv[1], a=np.arange(3_000_000))
'''


@test('U10 atomic writes: kill -9 during write leaves either nothing or a complete file (200 trials)')
def u10():
    d = tempfile.mkdtemp(dir=os.environ.get('TMPDIR')); target = f'{d}/x.npz'; r = np.random.default_rng(3)
    for i in range(200):
        if os.path.exists(target): os.unlink(target)
        p = subprocess.Popen([PY, '-c', WRITER % EXP, target])
        time.sleep(float(r.uniform(0.05, 0.6))); p.kill(); p.wait()
        if os.path.exists(target):
            assert np.load(target)['a'].shape == (3_000_000,)
    leftovers = [f for f in os.listdir(d) if f.startswith('.tmp_')]
    assert len(leftovers) <= 200            # killed temp files may remain but never replace the target


@test('U11 verify_freeze: passes on matching tree; fails on 1-byte change, unlisted script, unknown deviation')
def u11():
    d = tempfile.mkdtemp(dir=os.environ.get('TMPDIR')); open(f'{d}/a.py', 'w').write('x=1\n'); open(f'{d}/b.md', 'w').write('p\n')
    ff = f'{d}/FREEZE'; open(ff, 'w').write(''.join(f'{vc.sha256_file(f"{d}/{n}")}  {n}\n' for n in ('a.py', 'b.md')))
    dv = f'{d}/DEV.md'; open(dv, 'w').write('# deviations\n\n## DEV-001\nreason\n')
    assert vc.verify_freeze(ff, d, script=f'{d}/a.py')
    assert vc.verify_freeze(ff, d, script=f'{d}/a.py', deviation='DEV-001', deviations_file=dv)
    for bad in (lambda: vc.verify_freeze(ff, d, script=f'{d}/c.py'),
                lambda: vc.verify_freeze(ff, d, deviation='DEV-002', deviations_file=dv)):
        try: bad(); raise AssertionError('passed')
        except vc.FreezeError: pass
    open(f'{d}/a.py', 'w').write('x=2\n')
    try: vc.verify_freeze(ff, d); raise AssertionError('passed')
    except vc.FreezeError: pass
    open(ff, 'a').write(f'{vc.sha256_file(f"{d}/a.py")}  a.py\n')       # deviation appends the new hash
    assert vc.verify_freeze(ff, d)


LOCKER = r'''
import sys, time; sys.path.insert(0, %r); import v7_common as vc
fh = vc.chip_lock(sys.argv[1], wait_s=float(sys.argv[3])); time.sleep(float(sys.argv[2]))
'''


@test('U12 chip_lock: a second process exits 75 while the first holds the lock')
def u12():
    d = tempfile.mkdtemp(dir=os.environ.get('TMPDIR')); lk = f'{d}/chip.lock'
    p1 = subprocess.Popen([PY, '-c', LOCKER % EXP, lk, '4', '0']); time.sleep(1.0)
    rc = subprocess.run([PY, '-c', LOCKER % EXP, lk, '0', '0']).returncode
    assert rc == 75, rc
    t0 = time.time(); rc2 = subprocess.run([PY, '-c', LOCKER % EXP, lk, '0', '30']).returncode   # waits for p1
    p1.wait(); assert rc2 == 0 and time.time() - t0 > 1.0, (rc2, time.time() - t0)


@test('U13 packbits round trip')
def u13():
    r = np.random.default_rng(4)
    for _ in range(50):
        Wt = (r.random((1, 1, 2048, int(r.integers(1, 401)))) < 0.05).astype(np.int8)
        pk, sh = vc.packbits_weights(Wt)
        assert np.array_equal(vc.unpack_weights(pk, sh), Wt.reshape(sh))


@test('U-draw draw_class on real names: all 40 types pass, deterministic, roles disjoint, guard = adjacent 5-deg step')
def udraw():
    for i, c in enumerate(TYPES):
        args = (vc.list_tifs(vc.DATA_ROOT, 'train', c), vc.list_tifs(vc.DATA_ROOT, 'test_30', c), vc.list_tifs(vc.DATA_ROOT, 'test_45', c))
        d = vc.draw_class(i, *args); d2 = vc.draw_class(i, *args)
        assert d == d2
        assert len(d['val']) == 40 and len(d['train']) == 160 and len(d['pool']) == 200 and len(d['test30']) == 400 and len(d['test45']) == 400
        assert not set(d['val']) & set(d['train'])
        band = d['band_az']
        for g in d['guard_az']:
            assert min(vc.circ(g, b) for b in band) == 5
        assert len(d['guard_az']) <= 2
        assert all(min(vc.circ(vc.parse_name(f)[3], b) for b in band) >= 10 for f in d['train'])
        assert len(set(d['test30'])) == 400 and len(set(d['test45'])) == 400


@test('U-holm Holm step-down textbook example; NaN treated as 1')
def uholm():
    r = vc.holm({'a': 0.01, 'b': 0.04, 'c': 0.03, 'd': 0.005})
    assert r == {'d': True, 'a': True, 'c': False, 'b': False}, r
    r = vc.holm({'a': 0.001, 'b': float('nan'), 'c': 0.012, 'd': 0.02})
    assert r == {'a': True, 'c': True, 'd': True, 'b': False}, r


@test('U7b evaluate: cand = all classes (unrestricted readout) lets unseen classes win; within-new; confusion shape')
def u7b():
    S = np.zeros((4, 6), np.float32); S[:, 5] = 3; S[0, 0] = 5; S[2, 3] = 9      # class 5 unseen, highest everywhere
    y = np.array([0, 1, 3, 4]); seen = [0, 1, 2, 3, 4]; base = [0, 1, 2]; new = [3, 4, 5]
    e = vc.evaluate(S, y, seen, base, new)
    e_all = vc.evaluate(S, y, seen, base, new, cand=range(6), full_conf=True)
    assert e['all']['n'] == 4 and e_all['all']['n'] == 4
    assert abs(e['all']['exp'] - (1 + 1 / 5 + 1 + 1 / 5) / 4) < 1e-12, e['all']['exp']
    assert abs(e_all['all']['exp'] - (1 + 0 + 1 + 0) / 4) < 1e-12
    assert np.array(e_all['confusion']).shape == (5, 6)
    assert abs(e['within_new_exp'] - (1 + 0.5) / 2) < 1e-12, e['within_new_exp']


@test('T-P1b load_image guard: every non-training path under the data root needs the freeze (no file is opened)')
def tp1b():
    def nofreeze():
        raise vc.FreezeError('no freeze (test)')
    root = vc.DATA_ROOT
    for rel in ('EOC_depression/test_30/X/a.tif', 'EOC_depression/test_45/X/a.tif', 'EOC_depression/test/X/a.tif',
                'EOC_depression/test_60/X/a.tif', 'SOC_40classes/test/X/a.tif', 'SOC_40classes/train/X/a.tif'):
        vc._FROZEN_OK = None
        try:
            vc.load_image(f'{root}/{rel}', freeze_check=nofreeze); raise AssertionError(rel)
        except vc.FreezeError:
            pass
    vc._FROZEN_OK = None
    try:
        vc.load_image(f'{root}/EOC_depression/train/NoSuchType/none.tif', freeze_check=nofreeze); raise AssertionError('no error')
    except FileNotFoundError:
        pass                                                        # training path passes the guard (file absent)
    vc._FROZEN_OK = None


if __name__ == '__main__':
    sys.exit(run_all(globals()))
