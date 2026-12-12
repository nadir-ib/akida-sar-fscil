"""Synthetic tests for addendum V7-M (exp/addendum_mstar). No MSTAR 15 deg image is read (every image test uses a
synthetic tree; the loader-refusal tests use non-existent file names and a failing freeze check, so nothing is opened)
and the chip is never touched (the learning layer is replaced by synth_m.FakeModel; akida is not imported; no lock).
The optional M-AK test runs F_sw in the akida SOFTWARE backend and is skipped unless MSTAR_TEST_AKIDA_SW=1.
Run: CUDA_VISIBLE_DEVICES=-1 taskset -c 0-3,6-31 /home/umut/DEV/neuromorphic/venv/bin/python exp/addendum_mstar/tests/test_mstar.py [prefix ...]"""
import os, sys, json, glob, tempfile, shutil, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); AM = os.path.dirname(HERE); EXP = os.path.dirname(AM)
sys.path.insert(0, HERE); sys.path.insert(0, AM); sys.path.insert(0, EXP); sys.path.insert(0, f'{EXP}/v7_tests')
import numpy as np
import mstar_common as mc
import v7_common as vc
from harness import test, run_all, Skip, PY
import synth_m

os.makedirs(f'{mc.RUNS_M}/tmp', exist_ok=True)
TMP = tempfile.mkdtemp(prefix='mstar_test_', dir=f'{mc.RUNS_M}/tmp')
ROOT = f'{TMP}/SOC_50classes'
EXPECT = synth_m.tree(ROOT)
RUN = f'{TMP}/run'; FEAT = f'{RUN}/feat/f_clite.npz'
os.makedirs(f'{RUN}/feat', exist_ok=True); synth_m.feats(FEAT)
OK = lambda: True


def fail_check():
    raise vc.FreezeError('synthetic: not frozen')


def patched_fc():
    import fscil_chip_v7 as fc
    fc.build = synth_m.fake_build
    return fc


# ------------------------------------------------------------------ manifest
@test('M-1 manifest: counts, V6 band rule, guard > 5 deg, disjoint roles, ids and published order, deterministic')
def m1():
    import make_manifest as mm
    a = mm.manifest(ROOT, EXPECT, v6_path='/nonexistent'); b = mm.manifest(ROOT, EXPECT, v6_path='/nonexistent')
    assert a == b and a['files_sha'] == mm.files_sha(a['classes'])
    assert [c for c, _ in mc.NOVEL] == a['session_order'] == ['ZIL131', 'T62', 'D7', 'BTR_60', 'T72', 'ZSU_23_4']
    ids = {c: e['id'] for c, e in a['classes'].items()}
    assert [c for c, _ in sorted(ids.items(), key=lambda kv: kv[1])] == [c for c, _ in mc.BASE + mc.NOVEL]
    rng = np.random.default_rng([0, 1717])
    for c, suf in mc.BASE:                                    # independent re-implementation of mstar_data.py band
        e = a['classes'][c]; tr = mc.files(ROOT, 'train', c, suf)
        az = np.array([mc.train_xml(ROOT, c, f)[0] for f in tr]); order = np.argsort(az)
        nv = int(round(len(tr) * 0.2)); st = int(rng.integers(len(tr))); vi = set(order[(st + np.arange(nv)) % len(tr)].tolist())
        assert e['val'] == [tr[j] for j in range(len(tr)) if j in vi]
        assert not (set(e['val']) & set(e['train'])) and not (set(e['guard']) & set(e['train'] + e['val']))
        assert all(min(vc.circ(t, v) for v in e['val_az']) > 5 for t in e['train_az'])
        assert all(min(vc.circ(int(mc.train_xml(ROOT, c, g)[0]), v) for v in e['val_az']) <= 5 for g in e['guard'])
        assert sorted(e['val'] + e['guard'] + e['train']) == tr and 'HB99999.999.tif' not in tr
    for c, _ in mc.NOVEL:
        e = a['classes'][c]; assert len(e['pool']) == EXPECT[c][0] and len(e['pool_az']) == len(e['pool'])
    try:
        bad = dict(EXPECT); bad['T62'] = (1, 1); mm.manifest(ROOT, bad, v6_path='/nonexistent'); raise RuntimeError('no abort')
    except AssertionError:
        pass


@test('M-1b manifest validation equals the V6 MSTAR manifest rule (synthetic V6 manifest built by the V6 algorithm)')
def m1b():
    import make_manifest as mm
    a = mm.manifest(ROOT, EXPECT, v6_path='/nonexistent')
    v6 = {'files': {c: {'val': list(reversed(e['val']))} for c, e in a['classes'].items() if e['role'] == 'base'}}
    p = f'{TMP}/v6_manifest.json'; json.dump(v6, open(p, 'w'))
    assert mm.v6_val_check(a['classes'], p) == {c: True for c, _ in mc.BASE}
    v6['files']['2S1']['val'] = v6['files']['2S1']['val'][1:]; json.dump(v6, open(p, 'w'))
    assert mm.v6_val_check(a['classes'], p)['2S1'] is False


# ------------------------------------------------------------------ loader guard
@test('M-2 loader: test images refused before the freeze check passes (checked before opening); other trees refused')
def m2():
    real_test = f'{mc.ROOT_M}/test/BTR70/DOES_NOT_EXIST_GUARD_TEST.tif'          # never exists; never opened
    for p, chk in ((real_test, fail_check), (f'{ROOT}/test/BTR70/HB20000.004.tif', fail_check)):
        mc._OK.clear()
        try:
            mc.load_image_m(p, root=os.path.dirname(os.path.dirname(os.path.dirname(p))), freeze_check=chk)
            raise RuntimeError('not refused')
        except vc.FreezeError:
            pass
    for p in (f'{vc.DATA_ROOT}/EOC_depression/train/X/none.tif', f'{mc.ROOT_M}/train/Buick_GL8/none.tif',
              f'{mc.ROOT_M}/README_none.txt'):
        try:
            mc.load_image_m(p, freeze_check=OK); raise RuntimeError(f'not refused {p}')
        except vc.FreezeError:
            pass
    mc._OK.clear()
    im = mc.load_image_m(f'{ROOT}/train/BTR70/HB10000.004.tif', root=ROOT, freeze_check=fail_check)
    assert im.shape == (128, 128) and im.dtype == np.uint8
    im = mc.load_image_m(f'{ROOT}/test/BTR70/HB20000.004.tif', root=ROOT, freeze_check=OK)
    assert im.shape == (128, 128)


@test('M-2b no addendum freeze file yet: verify_freeze_m fails, so the real loader refuses every 15 deg path')
def m2b():
    if os.path.exists(mc.FREEZE_M):
        raise Skip('FREEZE_M exists (post-freeze); pre-freeze check not applicable')
    try:
        mc.verify_freeze_m(); raise RuntimeError('verified without a freeze file')
    except vc.FreezeError:
        pass
    mc._OK.clear()
    try:
        mc.load_image_m(f'{mc.ROOT_M}/test/BTR70/DOES_NOT_EXIST_GUARD_TEST.tif'); raise RuntimeError('not refused')
    except vc.FreezeError:
        pass


# ------------------------------------------------------------------ arrays
@test('M-3 arrays: V7 schema keys, labels (base 0-3, pool local 0-5, test 0-9), shapes, azimuths; dup across roles aborts')
def m3():
    import make_manifest as mm, build_arrays as ba
    man = mm.manifest(ROOT, EXPECT, v6_path='/nonexistent')
    arr, within = ba.build(man, ROOT, freeze_check=OK)
    assert set(arr) == {'Xtr', 'ytr', 'tr_az', 'Xva', 'yva', 'va_az', 'Xnp', 'ynp', 'pool_az', 'Xte', 'yte'}
    assert arr['Xtr'].shape[1:] == (128, 128, 1) and arr['Xte'].shape[0] == 12 * 10
    assert sorted(set(arr['ytr'].tolist())) == [0, 1, 2, 3] and sorted(set(arr['ynp'].tolist())) == list(range(6))
    assert arr['ynp'].tolist() == sum([[i] * EXPECT[c][0] for i, (c, _) in enumerate(mc.NOVEL)], [])
    assert arr['pool_az'].tolist() == sum([man['classes'][c]['pool_az'] for c, _ in mc.NOVEL], [])
    root2 = f'{TMP}/dup/SOC_50classes'; ex2 = synth_m.tree(root2, dup_test_of_train=True)
    man2 = mm.manifest(root2, ex2, v6_path='/nonexistent')
    try:
        ba.build(man2, root2, freeze_check=OK); raise RuntimeError('duplicate not caught')
    except AssertionError as e:
        assert 'pixel-identical' in str(e)


# ------------------------------------------------------------------ fixed order
@test('M-4 fixed_order: seq -> published order (4..9, one class per session); step unchanged; restored after the block')
def m4():
    orig = vc.sessions_for
    with mc.fixed_order():
        assert vc.sessions_for('seq', 1, 3, list(range(4, 10))) == [[4], [5], [6], [7], [8], [9]]
        assert vc.sessions_for('step', 1, 3, list(range(4, 10))) == [list(range(4, 10))]
    assert vc.sessions_for is orig


# ------------------------------------------------------------------ learning arms (fake learner)
def arm(name, out, R=3, stop_after=None, dev=None):
    patched_fc(); import fscil_mstar as fm
    return fm.run_arm(FEAT, name, out, R=R, dev=dev, stop_after=stop_after, argv=['test'])


@test('M-5 arms (fake learner): schema, 7 sessions, seen sets, published order, shot rule, test45 removed, weights keys')
def m5():
    out = f'{RUN}/arms'
    for a in ('F_sw', 'F_sw_alt'):
        arm(a, out)
    arm('F', out, dev='FAKE_DEVICE')
    Z = np.load(FEAT)
    for a in ('F', 'F_sw', 'F_sw_alt'):
        d = json.load(open(f'{out}/{a}.json')); assert len(d['runs']) == 3 and 'test45' not in json.dumps(d)
        for r in d['runs']:
            assert r['order'] == list(range(4, 10)) and r['K'] == 5 and r['mode'] == 'seq' and r['NPC'] == 10 and r['U'] == 100
            seen = [s['seen'] for s in r['sessions']]
            assert seen == [list(range(4 + i)) for i in range(7)]
            for c, idx in r['shots'].items():
                assert len(idx) == 5 and all(Z['ynp'][i] == int(c) - 4 for i in idx)
                az = [int(Z['pool_az'][i]) for i in idx]
                assert all(vc.circ(x, y) >= 10 for i, x in enumerate(az) for y in az[i + 1:])
            if a == 'F':
                assert r['chip_check_rows'] == [1000] * 7 and r['predict_classes_agree'] == 1.0
        w = np.load(f'{out}/{a}_weights.npz'); assert sorted(w.files) == sorted([f'r{p}_K5_seq_s{s}{t}' for p in range(3) for s in range(7) for t in ('', '_TL')])
    f, s = (json.load(open(f'{out}/{a}.json'))['runs'] for a in ('F', 'F_sw'))
    assert [r['shots'] for r in f] == [r['shots'] for r in s] and [r['init_sha'] for r in f] == [r['init_sha'] for r in s]
    alt = json.load(open(f'{out}/F_sw_alt.json'))['runs']
    assert [r['init_sha'] for r in alt] != [r['init_sha'] for r in s]


@test('M-5b resume: interrupted run (stop after 1 trial) + resume is byte-identical to an uninterrupted run; input change refused')
def m5b():
    a, b = f'{TMP}/res_a', f'{TMP}/res_b'
    arm('F_sw', a, R=2); arm('F_sw', b, R=2, stop_after=1); arm('F_sw', b, R=2)
    za, zb = np.load(f'{a}/F_sw_weights.npz'), np.load(f'{b}/F_sw_weights.npz')
    assert sorted(za.files) == sorted(zb.files) and all(za[k].tobytes() == zb[k].tobytes() for k in za.files)
    assert json.load(open(f'{a}/F_sw.json'))['runs'] == json.load(open(f'{b}/F_sw.json'))['runs']
    try:
        arm('F_sw', b, R=3); raise RuntimeError('mixed checkpoints accepted')
    except RuntimeError as e:
        assert 'different inputs' in str(e)


@test('M-5c fault injection: a flipped weight bit before the host product aborts the hardware arm (ChipMismatch)')
def m5c():
    fc = patched_fc(); import fscil_mstar as fm
    orig = fc.readback

    def bad(m, DIM, U):
        Wt, TL = orig(m, DIM, U); Wt = Wt.copy(); Wt[0, 0] = 1 - Wt[0, 0]; return Wt, TL
    fc.readback = bad
    try:
        fm.run_arm(FEAT, 'F', f'{TMP}/inject', R=1, dev='FAKE_DEVICE'); raise RuntimeError('no abort')
    except fc.ChipMismatch:
        pass
    finally:
        fc.readback = orig


@test('M-5d hardware arm without a device is refused in run_arm (main() is the only place that opens the chip)')
def m5d():
    patched_fc(); import fscil_mstar as fm
    try:
        fm.run_arm(FEAT, 'F', f'{TMP}/nodev', R=1, dev=None); raise RuntimeError('ran without device')
    except AssertionError:
        pass


# ------------------------------------------------------------------ host heads
@test('M-6 host tuning: 4 rotations x 5 pseudo-repeats, base keys only, shots from the pseudo-new class training rows')
def m6():
    import host_mstar as hm
    out = hm.tune(FEAT, f'{RUN}/host', f'{RUN}/feat/c_cont.npz', argv=['test'])
    Z = np.load(FEAT)
    assert set(out['keys_read']) <= {'Ftr', 'ytr', 'tr_az', 'Fva', 'yva', 'va_az'} and out['keys_read_cont'] == ['Ctr', 'Cva']
    assert len(out['rotations']) == 4
    for r in out['rotations']:
        assert len(r['shots']) == 5 and sorted(r['pseudo_base']) == sorted(set(range(4)) - {r['pseudo_new']})
        for s in r['shots']:
            (idx,) = s.values(); assert len(idx) == 5 and all(Z['ytr'][i] == r['pseudo_new'] for i in idx)
    for h in ('teen', 'slda', 'fecam', 'ridge', 'logreg', 'fecam_cont'):
        e = out['heads'][h]; assert e['grid'][0] == e['default'] and e['chosen'] in e['grid']
        assert len(e['pseudo_HA_per_episode'][0]) == 20


@test('M-7 host run (plain, aug): published order, same shots as the arms, final 5q == 6-way step for order-free heads')
def m7():
    import host_mstar as hm
    for aug in (False, True):
        hm.run(FEAT, f'{RUN}/host', aug, R=3, cont=f'{RUN}/feat/c_cont.npz', argv=['test'], threads=4)
    d = json.load(open(f'{RUN}/host/host_aug.json')); assert 'test45' not in json.dumps(d)
    seq = [r for r in d['runs'] if r['mode'] == 'seq']; step = {r['rep']: r for r in d['runs'] if r['mode'] == 'step'}
    arms = json.load(open(f'{RUN}/arms/F.json'))['runs']
    assert [r['shots'] for r in seq] == [r['shots'] for r in arms]
    for r in seq:
        assert r['order'] == list(range(4, 10)) and len(r['sessions']) == 7
        for h in ('ncm', 'ncm_cont', 'cl2n', 'teen', 'fecam', 'binproto', 'logreg'):
            assert r['sessions'][-1]['test30'][h]['all']['exp'] == step[r['rep']]['sessions'][-1]['test30'][h]['all']['exp'], h
    z = np.load(f'{RUN}/host/host_aug_scores.npz'); assert 'ncm__r2_K5_acq' in z.files and z['ncm__r2_K5_acq'].shape == (1100, 10)


# ------------------------------------------------------------------ replay + analysis
@test('M-8 replay check: identical replay PASS; one flipped byte FAIL with key and count')
def m8():
    import replay_check as rc
    arm('F', f'{RUN}/replay', R=2, dev='FAKE_DEVICE')
    r = rc.compare(f'{RUN}/arms', f'{RUN}/replay'); assert r['verdict'] == 'PASS' and r['n_keys'] == 28, r
    vc.atomic_json(f'{RUN}/replay/replay_result.json', r)
    bad = f'{TMP}/replay_bad'; shutil.copytree(f'{RUN}/replay', bad)
    z = dict(np.load(f'{bad}/F_weights.npz')); k = 'r1_K5_seq_s6'; z[k] = z[k].copy(); z[k][0, 0] ^= 1
    np.savez_compressed(f'{bad}/F_weights.npz', **z)
    r2 = rc.compare(f'{RUN}/arms', bad); assert r2['verdict'] == 'FAIL' and r2['mismatches'][0]['key'] == k and r2['mismatches'][0]['n_diff'] == 1


@test('M-9 analysis: tables, Avg/PD arithmetic, recomputed chip scores, frontier default point, AUSUC, HW-SW, hash log')
def m9():
    import analyze_mstar as am, v7_posthoc as ph
    res = am.analyze(RUN, f'{RUN}/replay/replay_result.json')
    t = res['tables']['F']; A = np.array(t['A_mean'])
    assert len(A) == 7 and abs(t['avg_acc']['mean'] - A.mean()) < 1e-9 and abs(t['pd']['mean'] - (A[0] - A[-1])) < 1e-9
    for k in ('F_sw', 'F_sw_alt', 'host_aug:ncm', 'host_aug:ncm_cont', 'host_aug:cl2n', 'host_aug:teen', 'host_aug:fecam',
              'host_aug:logreg', 'host_aug:binproto', 'host_plain:ncm'):
        assert k in res['tables'] and res['tables'][k]['n_trials'] == 3, k
    mb = res['matched_base_F_vs_ncm_aug']
    assert 0 <= mb['ausuc_chip']['mean'] <= 1 and 0 <= mb['ausuc_ncm']['mean'] <= 1 and len(mb['ausuc_diff']['ci95_trials']) == 2
    assert res['checks']['replay']['verdict'] == 'PASS' and res['checks']['same_shots_all_learners']
    assert res['checks']['F_chip_check_rows'] == [[1000] * 7]
    assert {'F_minus_F_sw', 'F_sw_minus_F_sw_alt'} <= set(res['hw_minus_sw']['new'])
    assert len(res['placement_FCPC_table5']['rows']) == 15 + 9 and 'No rank' in res['placement_FCPC_table5']['caveat']
    for row in res['placement_FCPC_table5']['rows']:          # BLOCK-1: placement on argmax, tie credit alongside
        if row['source'] != 'this addendum':
            continue
        assert row['readout'].startswith('argmax') and {'A_tie', 'avg_acc_tie', 'pd_tie'} <= set(row)
        assert abs(row['avg_acc'] - np.mean(row['A'])) < 1e-9 and abs(row['pd'] - (row['A'][0] - row['A'][-1])) < 1e-9
        assert abs(row['avg_acc_tie'] - np.mean(row['A_tie'])) < 1e-9
    fr = [r for r in res['placement_FCPC_table5']['rows'] if r['method'] == 'F (chip)'][0]
    assert fr['A'] == res['tables']['F']['A_argmax_mean'] and 'base ids' in res['placement_FCPC_table5']['readout_note']
    S = np.zeros((4, 10), np.float32); S[:, 0] = 1; y = np.array([0, 1, 4, 5])  # frontier sanity on a toy matrix
    beta, B, N, Q = ph.exact_frontier(S, y, nb=4); assert B[0] == 50 and N[-1] >= 0
    out = f'{TMP}/evidence/mstar_result.json'; log = f'{TMP}/evidence/RESULT_HASHES.sha256'
    import v7_aggregate as va
    va.write_strict(out, res); n = am.append_hash_log(log, am.result_files(RUN) + [out], 'test')
    lines = [l for l in open(log) if not l.startswith('#')]
    assert n == len(lines) and not any('/ckpt/' in l for l in lines) and lines[-1].split()[0] == vc.sha256_file(out)


@test('M-9c NaN trials: summ/paired use finite trials and count the NaN ones (MINOR-5)')
def m9c():
    import analyze_mstar as am
    s_ = am.summ([1.0, float('nan'), 3.0]); assert s_['mean'] == 2.0 and s_['n'] == 2 and s_['n_nan'] == 1
    p_ = am.paired([1.0, float('nan'), 3.0, 2.0]); assert p_['n'] == 3 and p_['n_nan'] == 1 and len(p_['ci95_trials']) == 2
    assert am.paired([float('nan')] * 3)['ci95_trials'] is None and am.summ([float('nan')])['mean'] is None


def _freeze_text(header='# frozen_at 2026-01-01T00:00:00Z', drop=None, corrupt=None):
    import freeze_m as fz
    lines = [header] if header is not None else []
    for m in fz.members():
        if m == drop:
            continue
        h = vc.sha256_file(m if os.path.isabs(m) else f'{mc.REPO}/{m}')
        lines.append(f"{'0' * 64 if m == corrupt else h}  {m}")
    return '\n'.join(lines) + '\n'


@test('M-11b strict addendum freeze check (MAJOR-1): empty, header-only, bad header, partial, wrong hash refused; full passes')
def m11b():
    if not os.path.exists(mc.ADDENDUM) or not os.path.exists(mc.MANIFEST):
        raise Skip('addendum text or manifest not present')
    p = f'{TMP}/FREEZE_M_probe.sha256'
    cases = {'empty': '', 'header only': '# frozen_at 2026-01-01T00:00:00Z\n',
             'no header': _freeze_text(header=None), 'header without zone': _freeze_text('# frozen_at 2026-01-01T00:00:00'),
             'partial (no addendum)': _freeze_text(drop='docs/paper/evidence/v7_addendum/ADDENDUM_V7_M.md'),
             'partial (no harness)': _freeze_text(drop='exp/v7_tests/harness.py'),
             'partial (no vendor h5)': _freeze_text(drop=vc.VENDOR_H5),
             'wrong hash': _freeze_text(corrupt='exp/addendum_mstar/mstar_common.py')}
    for name, txt in cases.items():
        open(p, 'w').write(txt)
        try:
            mc.verify_freeze_m(freeze_file=p); raise RuntimeError(f'accepted: {name}')
        except vc.FreezeError:
            pass
    open(p, 'w').write(_freeze_text())
    assert mc.verify_freeze_m(freeze_file=p, script=f'{AM}/analyze_mstar.py')
    try:
        mc.verify_freeze_m(freeze_file=p, script=f'{EXP}/run_v7.py'); raise RuntimeError('unlisted script accepted')
    except vc.FreezeError:
        pass
    mc._OK.clear()                                            # the loader uses the same strict check: a refused file
    open(p, 'w').write('# frozen_at 2026-01-01T00:00:00Z\n')  # never lets a (non-existent) 15 deg path through
    try:
        mc.load_image_m(f'{mc.ROOT_M}/test/BTR70/DOES_NOT_EXIST_GUARD_TEST.tif',
                        freeze_check=lambda: mc.verify_freeze_m(freeze_file=p)); raise RuntimeError('not refused')
    except vc.FreezeError:
        pass
    mc._OK.clear()


@test('M-13 run_real.sh step hashing (MAJOR-3): files written by a step are hashed at once; ckpt/logs/partials excluded')
def m13():
    sh = open(f'{AM}/run_real.sh').read()
    fn = sh[sh.index('hash_new() {'):sh.index('step() {')]
    d = f'{TMP}/hashprobe'; run, ev = f'{d}/runs/MSTAR', f'{d}/ev'
    for q in (f'{run}/ckpt', f'{run}/logs', f'{run}/arms', ev):
        os.makedirs(q, exist_ok=True)
    mark = f'{run}/logs/.mark_x'; open(mark, 'w').close(); os.utime(mark, (1, 1))
    for q in (f'{run}/arms/F.json', f'{run}/ckpt/F.r0.json', f'{run}/logs/x.log', f'{run}/arms/.part_a.npz', f'{ev}/r.json'):
        open(q, 'w').write(q)
    script = f'R={d}; RUN={run}; EV={ev}; HL={ev}/RESULT_HASHES.sha256\n{fn}\nhash_new {mark} x\n'
    p = subprocess.run(['bash', '-c', script], capture_output=True, text=True); assert p.returncode == 0, p.stderr
    lines = open(f'{ev}/RESULT_HASHES.sha256').read().splitlines()
    assert lines[0].startswith('# step x') and sorted(l.split()[1] for l in lines[1:]) == ['ev/r.json', 'runs/MSTAR/arms/F.json']
    assert lines[1].split()[0] == vc.sha256_file(f'{ev}/r.json') or lines[2].split()[0] == vc.sha256_file(f'{ev}/r.json')
    assert subprocess.run(['bash', '-n', f'{AM}/run_real.sh']).returncode == 0



@test('M-9b no device path was used: akida not imported by any test so far (the fine-tune test M-10 imports cnn2snn, which imports the akida package but lists no device)')
def m12():
    assert 'akida' not in sys.modules, 'akida imported'


# ------------------------------------------------------------------ fine-tune wrapper (TF, CPU; tiny synthetic arrays)
@test('M-10 fine-tune wrapper: frozen V7 train() with Dense(4); B1ft saved with manifest; second call never re-trains')
def m10():
    import finetune as ft
    rd = f'{TMP}/ft'; os.makedirs(rd, exist_ok=True)
    r = np.random.default_rng(5)
    X = r.integers(0, 256, (24, 128, 128, 1), dtype=np.uint8); y = np.repeat(np.arange(4), 6).astype(np.int32)
    np.savez_compressed(f'{rd}/arrays.npz', Xtr=X[::2], ytr=y[::2], Xva=X[1::2], yva=y[1::2])
    out, new = ft.finetune(rd, max_epochs=1, freeze_sha='SYNTHETIC')
    man = json.load(open(f'{out}/manifest.json'))
    assert new and man['n_base'] == 4 and man['epochs'] == 1 and man['attempt'] == 1 and man['freeze_sha256'] == 'SYNTHETIC'
    assert os.path.exists(f'{rd}/PREP_OK') and vc.validate_output(out)
    out2, new2 = ft.finetune(rd, max_epochs=1, freeze_sha='SYNTHETIC'); assert out2 == out and not new2
    assert json.load(open(f'{rd}/B1ft.attempts.json'))['attempts'] == 1


@test('M-11 freeze writer dry run: members include the addendum code, the imported V7 modules and the vendor model')
def m11():
    if not os.path.exists(mc.ADDENDUM) or not os.path.exists(mc.MANIFEST):
        raise Skip('addendum text or manifest not present')
    import freeze_m as fz
    mem = fz.members()
    for p in ('exp/addendum_mstar/fscil_mstar.py', 'exp/addendum_mstar/tests/test_mstar.py', 'exp/fscil_chip_v7.py',
              'exp/host_baselines_v7.py', 'exp/v7_posthoc.py', 'exp/mstar_data.py',
              'docs/paper/evidence/v7_addendum/ADDENDUM_V7_M.md', 'docs/paper/evidence/v7_addendum/mstar/manifest_M.json',
              'exp/v7_tests/harness.py'):
        assert p in mem, p
    assert mem[-1] == vc.VENDOR_H5
    p = f'{TMP}/FREEZE_test.sha256'; open(p, 'w').write('x\n')
    try:
        fz.main(['--out', p]); raise RuntimeError('overwrote')
    except SystemExit as e:
        assert 'refusing' in str(e)


@test('M-AK optional: F_sw in the akida SOFTWARE backend through fscil_mstar (MSTAR_TEST_AKIDA_SW=1 only)')
def mak():
    if os.environ.get('MSTAR_TEST_AKIDA_SW') != '1':
        raise Skip('set MSTAR_TEST_AKIDA_SW=1 to run (software backend only; never a device)')
    out = f'{TMP}/ak'
    p = subprocess.run([PY, f'{AM}/fscil_mstar.py', FEAT, '--arm', 'F_sw', '--out-dir', out, '--repeats', '1'],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='-1'), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    d = json.load(open(f'{out}/F_sw.json')); assert d['kind'] == 'chip_sw' and d['runs'][0]['order'] == list(range(4, 10))


if __name__ == '__main__':
    rc = run_all(globals(), sys.argv[1:] or None)
    if rc == 0 and os.environ.get('MSTAR_KEEP_TMP') != '1':
        shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(rc)
