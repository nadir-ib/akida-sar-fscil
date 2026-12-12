"""S-7 runner fault tests (c1 PLAN §4.13) on copies of the G3 smoke tree (runs_v7/tmp/g3_run, made by run_v7.py on
synthetic features). (i) rc 3 -> step .FAILED, fold FAILED, runner exit 1; (ii) one SIGSEGV -> retried, DONE;
(iii) truncated output -> re-run, DONE; (iv) PREP_OK missing -> FAILED after the deadline, no hang;
(v) chip lock contention: covered by U12 (test_common). Run: python exp/v7_tests/test_runner.py"""
import os, sys, json, shutil, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP); sys.path.insert(0, HERE)
import v7_common as vc
from harness import test, run_all, PY

SRC_TREE = f'{vc.RUNS}/tmp/g3h_run'; SRC_FEAT = f'{vc.RUNS}/tmp/g3h_src'
DIMS = json.dumps(dict(n_train=40, n_val=10, n_pool=200, n_test=30, n_test45=10, skip_prep=True))
ENV = dict(os.environ, TMPDIR=f'{vc.RUNS}/tmp')


def copy_fold0(name):
    d = f'{vc.RUNS}/tmp/runnertest_{name}'; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    shutil.copytree(f'{SRC_TREE}/EOC_f0', f'{d}/EOC_f0', ignore=shutil.ignore_patterns('old', 'DONE*', 'FAILED*', 'RETRIED'))
    return d


def runner(d, *extra):
    return subprocess.run([PY, f'{EXP}/run_v7.py', '--root', d, '--synthetic-features', SRC_FEAT, '--folds', '0', '--dims', DIMS] + list(extra),
                          env=ENV, capture_output=True, text=True)


@test('S-7 baseline: an intact copy validates DONE without re-running any step')
def s7base():
    d = copy_fold0('base'); t0 = time.time(); p = runner(d)
    assert p.returncode == 0 and os.path.exists(f'{d}/EOC_f0/DONE'), p.stdout + p.stderr
    assert time.time() - t0 < 120


@test('S-7(i) rc 3 in a step -> <out>.FAILED with log tail, fold FAILED (after the extra cycle), DONE absent, exit 1')
def s7i():
    d = copy_fold0('i'); os.unlink(f'{d}/EOC_f0/arms/C10_sw.json')
    p = runner(d, '--fault', 'C10_sw=3')
    assert p.returncode == 1, p.stdout
    assert os.path.exists(f'{d}/EOC_f0/FAILED') and not os.path.exists(f'{d}/EOC_f0/DONE')
    fl = json.load(open(f'{d}/EOC_f0/arms/C10_sw.json.FAILED')); assert fl['rc'] == 3 and fl['tries'] == 1
    assert os.path.exists(f'{d}/EOC_f0/RETRIED')


@test('S-7(ii) one SIGSEGV -> retried, step re-run for real, DONE')
def s7ii():
    d = copy_fold0('ii'); os.unlink(f'{d}/EOC_f0/arms/C10_sw.json')
    p = runner(d, '--fault', 'C10_sw=sigsegv_once')
    assert p.returncode == 0 and 'retry C10_sw rc=-11' in p.stdout and os.path.exists(f'{d}/EOC_f0/DONE'), p.stdout[-2000:]


@test('S-7(iii) truncated output -> validator rejects it, step re-runs, DONE')
def s7iii():
    d = copy_fold0('iii'); p0 = f'{d}/EOC_f0/arms/C10_sw.json'
    open(p0, 'r+').truncate(100); assert not vc.validate_output(p0)
    p = runner(d); assert p.returncode == 0 and vc.validate_output(p0) and os.path.exists(f'{d}/EOC_f0/DONE'), p.stdout[-2000:]


@test('S-7(iv) missing PREP_OK -> StepFailed after the deadline (no hang)')
def s7iv():
    import run_v7
    d = f'{vc.RUNS}/tmp/runnertest_iv'; shutil.rmtree(d, ignore_errors=True); os.makedirs(f'{d}/EOC_f0')
    R = run_v7.Runner(d, real=False, prep_deadline_s=2); R.dims = None
    t0 = time.time()
    try:
        R.fold_steps(0); raise AssertionError('no failure')
    except run_v7.StepFailed as e:
        assert 'deadline' in str(e) and time.time() - t0 < 60


@test('S-7(v) restart on a FAILED + RETRIED fold: FAILED is final, nothing re-runs')
def s7v():
    d = copy_fold0('v'); os.unlink(f'{d}/EOC_f0/arms/C10_sw.json')
    json.dump({'reason': 'x'}, open(f'{d}/EOC_f0/FAILED', 'w')); json.dump({}, open(f'{d}/EOC_f0/RETRIED', 'w'))
    p = runner(d)
    assert p.returncode == 1 and not os.path.exists(f'{d}/EOC_f0/arms/C10_sw.json') and not os.path.exists(f'{d}/EOC_f0/DONE'), p.stdout


@test('S-7(vi) backbone guard: older than frozen_at -> FreezeError; no freeze provenance -> FreezeError; valid -> passes')
def s7vi():
    import run_v7
    d = f'{vc.RUNS}/tmp/runnertest_vi'; shutil.rmtree(d, ignore_errors=True)
    b = f'{d}/EOC_f3/B1ft'; os.makedirs(b); h = f'{b}/model_quant_trunk.h5'; open(h, 'w').write('x')
    ff = f'{d}/FREEZE'; open(ff, 'w').write('# frozen_at 2026-10-08T12:00:00Z\n')
    orig = vc.FREEZE_FILE; vc.FREEZE_FILE = ff
    try:
        R = run_v7.Runner(d, real=True)
        os.utime(h, (1e9, 1e9))                                   # 2001: older than the freeze
        try: R.check_backbones(); raise AssertionError('old backbone passed')
        except vc.FreezeError: pass
        os.utime(h, None); json.dump({'freeze_sha256': None}, open(f'{b}/manifest.json', 'w'))
        try: R.check_backbones(); raise AssertionError('missing provenance passed')
        except vc.FreezeError: pass
        json.dump({'freeze_sha256': 'abc'}, open(f'{b}/manifest.json', 'w')); R.check_backbones()
        os.makedirs(f'{d}/JOINT/B1ft'); hj = f'{d}/JOINT/B1ft/model_quant_trunk.h5'; open(hj, 'w').write('x'); os.utime(hj, (1e9, 1e9))
        try: R.check_backbones(); raise AssertionError('old JOINT backbone passed')
        except vc.FreezeError: pass
    finally:
        vc.FREEZE_FILE = orig


@test('S-7(vii) extra cycle: a non-StepFailed prep error (FreezeError) -> PREP_FAILED + fold FAILED; the main thread survives')
def s7vii():
    import run_v7
    d = f'{vc.RUNS}/tmp/runnertest_vii'; shutil.rmtree(d, ignore_errors=True); os.makedirs(f'{d}/EOC_f0')
    json.dump({'reason': 'x'}, open(f'{d}/EOC_f0/FAILED', 'w'))
    R = run_v7.Runner(d, real=False, prep_deadline_s=4)
    def boom(f): raise vc.FreezeError('backbone older than frozen_at')
    R.prep_fold = boom
    st = R.fold_worker([0], None)
    assert st == {0: 'FAILED'}, st
    assert os.path.exists(f'{d}/EOC_f0/RETRIED') and os.path.exists(f'{d}/EOC_f0/FAILED.cycle1'), os.listdir(f'{d}/EOC_f0')
    assert 'FreezeError' in json.load(open(f'{d}/EOC_f0/PREP_FAILED'))['reason']
    shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(run_all(globals()))
