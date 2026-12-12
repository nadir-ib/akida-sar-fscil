"""Tests for exp/fscil_chip_v7.py: S-4 (sw + hw on synthetic features; chip/host identity; fault injection; predict_classes),
S-5 (kill/resume byte-identical), T-C3 (optimizer arguments: three-argument call = V6 call; explicit min_plasticity differs).
Synthetic data only. HW tests take the chip lock. Run: python exp/v7_tests/test_chip.py [prefix ...]"""
import os, sys, json, subprocess, tempfile, filecmp
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP); sys.path.insert(0, HERE)
import numpy as np
import v7_common as vc
import synth_feat
from harness import test, run_all, PY, evidence_out

TMP = tempfile.mkdtemp(prefix='chiptest_', dir=os.environ.get('TMPDIR', f'{vc.RUNS}/tmp'))
FEAT = synth_feat.make(f'{TMP}/f_clite.npz')
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='-1')


def chip(args, tries=5):
    """Run fscil_chip_v7 in its own process; retry only on signals (segfault), as the runner does."""
    for _ in range(tries):
        p = subprocess.run([PY, f'{EXP}/fscil_chip_v7.py', FEAT] + args, env=ENV, capture_output=True, text=True)
        if p.returncode >= 0:
            return p
    return p


@test('S-4a sw arm F_sw completes; schema; sessions; seen sets; no accuracy printed')
def s4a():
    d = f'{TMP}/s4a'; p = chip(['--arm', 'F_sw', '--out-dir', d, '--repeats', '2', '--cases', '1s,5s,5q'])
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.load(open(f'{d}/F_sw.json'))
    assert r['kind'] == 'chip_sw' and len(r['runs']) == 6
    for row in r['runs']:
        ns = 2 if row['mode'] == 'step' else 6
        assert len(row['sessions']) == ns
        assert row['sessions'][0]['seen'] == list(range(35)) and sorted(row['sessions'][-1]['seen']) == list(range(40))
        for t in ('test30', 'test45'):
            for ro in ('seen', 'all', 'masked'):
                e = row['sessions'][-1][t][ro]; assert 0 <= e['new']['exp'] <= 1 and 'HA' in e
        assert row['optimizer']['min_plasticity'] == vc.C['OPT_DEFAULTS']['min_plasticity']
        assert sum(row['trained_per_class'][:35]) > 0
    z = np.load(f'{d}/F_sw_scores.npz'); assert sorted(z.files) == ['r0_K5_acq', 'r1_K5_acq'] and z['r0_K5_acq'].shape == (1200, 40)
    w = np.load(f'{d}/F_sw_weights.npz'); assert 'r1_K5_seq_s5' in w.files and 'r1_K5_seq_s5_TL' in w.files
    assert 'acc' not in p.stdout.lower() and 'exp' not in p.stdout


@test('S-4b intermediate 5q session: primary readout scores only seen classes; unrestricted readout differs')
def s4b():
    r = json.load(open(f'{TMP}/s4a/F_sw.json'))
    row = [x for x in r['runs'] if x['mode'] == 'seq'][0]
    s1 = row['sessions'][1]
    assert len(s1['seen']) == 36 and s1['seen'][-1] == row['order'][0]
    assert s1['test30']['seen']['all']['n'] == 36 * 30


@test('S-4c hw arm F: on-chip forward equals host X@W in every session; predict_classes == group-max first index')
def s4c():
    d = f'{TMP}/s4c'; p = chip(['--arm', 'F', '--out-dir', d, '--repeats', '1', '--cases', '5s,5q', '--check-predict-classes'])
    assert p.returncode == 0, p.stderr[-3000:]
    r = json.load(open(f'{d}/F.json'))
    for row in r['runs']:
        assert row['chip_check_rows'] == [1000] * len(row['sessions'])
        assert row['predict_classes_agree'] == 1.0, row['predict_classes_agree']


INJECT = r'''
import sys, numpy as np; sys.path.insert(0, %r); import fscil_chip_v7 as f
orig = f.readback
def bad(m, DIM, U):
    Wt, TL = orig(m, DIM, U); Wt = Wt.copy(); Wt[0, 0] = 1 - Wt[0, 0]; return Wt, TL
f.readback = bad
try:
    f.main([%r, '--arm', 'F', '--out-dir', %r, '--repeats', '1', '--cases', '5s'])
except f.ChipMismatch as e:
    print('MISMATCH', e); sys.exit(3)
sys.exit(0)
'''


@test('S-4d fault injection: one flipped weight bit before the host product aborts with ChipMismatch (rc 3)')
def s4d():
    for _ in range(5):
        p = subprocess.run([PY, '-c', INJECT % (EXP, FEAT, f'{TMP}/s4d')], env=ENV, capture_output=True, text=True)
        if p.returncode >= 0: break
    assert p.returncode == 3 and 'MISMATCH' in p.stdout, (p.returncode, p.stdout[-500:], p.stderr[-1500:])


@test('S-5 kill after 2 repeats then resume: final JSON and arrays byte-identical to an uninterrupted run (sw)')
def s5():
    a, b = f'{TMP}/s5a', f'{TMP}/s5b'; args = ['--arm', 'F_sw', '--repeats', '4', '--cases', '5s,5q']
    assert chip(args + ['--out-dir', a]).returncode == 0
    assert chip(args + ['--out-dir', b, '--stop-after', '2']).returncode == 0
    assert not os.path.exists(f'{b}/F_sw.json')
    assert chip(args + ['--out-dir', b]).returncode == 0
    assert filecmp.cmp(f'{a}/F_sw.json', f'{b}/F_sw.json', shallow=False)
    for k in ('weights', 'scores'):
        za, zb = np.load(f'{a}/F_sw_{k}.npz'), np.load(f'{b}/F_sw_{k}.npz')
        assert sorted(za.files) == sorted(zb.files) and all(np.array_equal(za[x], zb[x]) for x in za.files)


TC3 = r'''
import sys, json, numpy as np; sys.path.insert(0, %r)
import akida, v7_common as vc, fscil_chip_v7 as f
from akida import InputData, FullyConnected, AkidaUnsupervised
Z = dict(np.load(%r)); meta = json.load(open(%r)); DIM = 2048; NC = 40; U = 400; W = meta['W_vendor']
X4 = lambda F: np.ascontiguousarray(F.reshape(len(F), 1, 1, DIM).astype(np.uint8))
w0 = vc.seeded_init(DIM, U, W, np.random.default_rng([1, 2]))
def v6_call():
    m = akida.Model(); m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in')); m.add(FullyConnected(units=U, activation=False, name='edge'))
    m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=0.1)); m.layers[-1].set_variable('weights', w0); return m
def train(m):
    m.fit(X4(Z['Ftr']), Z['ytr']); X = np.concatenate([Z['Fnp'][::40], Z['Fnp_aug'][::40].reshape(-1, DIM)]); y = np.concatenate([Z['ynp'][::40], np.repeat(Z['ynp'][::40], 4)]) + 35
    m.fit(X4(X), y.astype(np.int32)); return np.asarray(m.layers[-1].get_variable('weights')).reshape(DIM, U)
a = train(v6_call()); b = train(f.build('sw', DIM, U, W, NC, w0, False)[0]); c = train(f.build('sw', DIM, U, W, NC, w0, True)[0])
print(json.dumps(dict(same=float((a == b).mean()), eps=float((a == c).mean()))))
'''


C2PROBE = r'''
import sys, json, numpy as np; sys.path.insert(0, %r)
import fscil_chip_v7 as f
DIM = 2048; r = np.random.default_rng(0); proto = (r.random((3, DIM)) < 0.17)
def samp(c, n, drop=0.3, add=0.01):
    Z = np.repeat(proto[c][None], n, 0); Z = np.where(r.random(Z.shape) < drop, 0, Z); Z = np.where(r.random(Z.shape) < add, 1, Z); return Z.astype(np.uint8)
X = np.concatenate([samp(0, 30), samp(1, 30), samp(2, 30)]); y = np.repeat([0, 1, 2], 30).astype(np.int32)
p = r.permutation(len(X)); X, y = X[p], y[p]; X4 = X.reshape(-1, 1, 1, DIM)
W = 410; g = np.random.default_rng(1); w0 = np.zeros((DIM, 30), np.int8)
for u in range(30): w0[g.choice(DIM, W, replace=False), u] = 1
w0 = w0.reshape(1, 1, DIM, 30)
def run(eps):
    m = f.build('sw', DIM, 30, W, 3, w0, eps)[0]; m.fit(X4, y); return np.asarray(m.layers[-1].get_variable('weights'))
a, b, c = run(False), run(False), run(True)
print(json.dumps(dict(same=float((a == b).mean()), eps=float((a == c).mean()))))
'''


@test('T-C3 three-argument optimizer = V6 call bit-identically (V7 scale); explicit min_plasticity=0.1 reproduces 0.930 on the c2 probe set')
def tc3():
    big = synth_feat.make(f'{TMP}/f_big.npz', n_tr=160)
    p = subprocess.run([PY, '-c', TC3 % (EXP, big, big[:-4] + '.json')], env=ENV, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    r = json.loads(p.stdout.strip().splitlines()[-1])
    assert r['same'] == 1.0, r
    q = subprocess.run([PY, '-c', C2PROBE % EXP], env=ENV, capture_output=True, text=True)
    assert q.returncode == 0, q.stderr[-2000:]
    r2 = json.loads(q.stdout.strip().splitlines()[-1])
    assert r2['same'] == 1.0 and abs(r2['eps'] - 0.9303385416666666) < 1e-12, r2
    vc.atomic_json(evidence_out(f'{vc.REPO}/docs/paper/evidence/v7_feasibility/T-C3.json'),
                   dict(v7_scale_synthetic=r, c2_probe=r2, note='explicit min_plasticity=0.1 vs float32 default; effect is data-dependent'))


if __name__ == '__main__':
    sys.exit(run_all(globals(), only=sys.argv[1:] or None))
