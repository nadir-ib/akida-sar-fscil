"""Addendum (b) host-only end-to-end dry run (precondition P3). Never opens the akida device, never runs a hardware arm,
reads no test pixel (test features come from the existing JOINT feature file only).
  1. build_slice.py --fold 0 --standin  -> runs_v7_addendum/joint/dryrun/EOC_f0/feat/f_clite.npz (STAND-IN pool features)
  2. exp/fscil_chip_v7.py <slice> --arm F_sw and --arm F1_sw, --repeats 2 --cases 5s --require-freeze (frozen script,
     unchanged; the freeze check covers the scripts, not the feature file)
  3. exp/addendum_joint/ncm_aug.py <slice> --repeats 2 --cases 5s (host binary NCM(aug), host_baselines_v7 code)
  4. parse every output: schema, shot rule (acq, distinct azimuths >= 10 deg apart, kept pool only), session/readout
     structure, score-file keys, accuracies finite in [0, 1] (not printed), test45 placeholder flagged.
Outputs only under runs_v7_addendum/joint/dryrun/ (wiped arms/ and host/ at start). Result: dryrun/DRYRUN_RESULT.json."""
import os, sys, json, shutil, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import v7_common as vc

PY = '/home/umut/DEV/neuromorphic/venv/bin/python'
FOLD = 0
DRY = f'{vc.REPO}/runs_v7_addendum/joint/dryrun'
SL = f'{DRY}/EOC_f{FOLD}'
FEAT = f'{SL}/feat/f_clite.npz'
REPS, CASES = 2, '5s'


def run(cmd, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='3')
    t0 = time.time()
    with open(log, 'w') as fh:
        rc = subprocess.run([PY] + cmd, cwd=vc.REPO, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    assert rc == 0, f'rc={rc}: {cmd} (log {log})'
    return round(time.time() - t0, 1)


def acc_ok(ev):
    vals = [ev[k]['exp'] for k in ('base', 'new', 'all') if k in ev] + [ev['HA']['exp']]
    return all(np.isfinite(v) and 0 <= v <= 1 for v in vals)


def check_runs(res, Z, meta, readouts):
    NB = meta['n_base']; ynp, paz = Z['ynp'], Z['pool_az']
    assert len(res['runs']) == REPS, len(res['runs'])
    for r in res['runs']:
        assert r['K'] == 5 and r['mode'] == 'step' and r['shot_mode'] == 'acq'
        sh = vc.shots(ynp, paz, meta['seed'], r['rep'], 5, 'acq')          # recompute the stream: must match
        assert {str(c + NB): v for c, v in sh.items()} == r['shots'], 'shots differ from vc.shots on the slice'
        for c, v in r['shots'].items():
            a = paz[v]
            assert all(0 <= i < len(ynp) for i in v) and all(ynp[v] == int(c) - NB) and len(set(a.tolist())) == 5
            assert all(vc.circ(x, y) >= 10 for i, x in enumerate(a) for y in a[i + 1:])
        assert len(r['sessions']) == 2 and r['sessions'][1]['seen'] == list(range(40))
        for s in r['sessions']:
            for ro in readouts:
                ev = s['test30'][ro] if isinstance(s['test30'], dict) and ro in s['test30'] else s['test30']
                assert ev['all']['n'] == (14000 if len(s['seen']) == 35 else 16000), ev['all']['n']
                if len(s['seen']) == 40:
                    assert acc_ok(ev) and 'new_to_base_mass' in ev
    return True


def main():
    assert not ({4, 5} & os.sched_getaffinity(0)), 'run under taskset -c 0-3,6-31'
    for d in ('arms', 'host'):
        shutil.rmtree(f'{SL}/{d}', ignore_errors=True)
    os.makedirs(f'{DRY}/logs', exist_ok=True)
    out = dict(fold=FOLD, repeats=REPS, cases=CASES, label='DRY RUN, stand-in pool features (not JOINT); no result value',
               wall_s={})
    out['wall_s']['build_slice'] = run([f'{HERE}/build_slice.py', '--fold', str(FOLD), '--standin', '--require-freeze'],
                                       f'{DRY}/logs/build_slice.log')
    meta = json.load(open(FEAT[:-4] + '.json')); Z = dict(np.load(FEAT))
    assert meta['standin'] and meta['kind'].endswith('STANDIN') and meta['test45'] == 'not evaluated'
    assert {k: vc.sha_array(v) for k, v in Z.items()} == meta['sha']
    keys = {'Ftr', 'ytr', 'tr_az', 'Fva', 'yva', 'va_az', 'Fnp', 'ynp', 'pool_az', 'Fnp_aug', 'Fte', 'yte', 'Fte45', 'yte45'}
    ref = np.load(f'{vc.RUNS}/EOC_f{FOLD}/feat/f_clite.npz')
    assert set(Z) == keys == set(ref.files), set(Z) ^ set(ref.files)
    for k in keys:
        assert Z[k].dtype == ref[k].dtype and Z[k].shape[1:] == ref[k].shape[1:], k
    for k in ('ytr', 'tr_az', 'yva', 'va_az', 'yte'):
        assert np.array_equal(Z[k], ref[k]), k
    out['slice'] = dict(path=os.path.relpath(FEAT, vc.REPO), W_vendor=meta['W_vendor'], n_kept=int(len(Z['ynp'])),
                        shapes={k: list(v.shape) for k, v in Z.items()},
                        schema_vs_frozen_fold='same keys, dtypes, trailing shapes; ytr/tr_az/yva/va_az/yte identical')
    for arm in ('F_sw', 'F1_sw'):
        out['wall_s'][arm] = run(['exp/fscil_chip_v7.py', FEAT, '--arm', arm, '--repeats', str(REPS), '--cases', CASES,
                                  '--out-dir', f'{SL}/arms', '--require-freeze'], f'{DRY}/logs/{arm}.log')
        res = json.load(open(f'{SL}/arms/{arm}.json'))
        assert res['kind'] == 'chip_sw' and res['config']['W'] == meta['W_vendor'] and res['fold'] == FOLD
        assert res['config']['features_meta_sha'] == meta['sha']
        check_runs(res, Z, meta, ['seen'])
        for r in res['runs']:
            for s in r['sessions']:
                assert {'seen', 'all', 'masked'} <= set(s['test30']) and acc_ok(s['test30']['seen']) if len(s['seen']) == 40 else True
        sc = np.load(f'{SL}/arms/{arm}_scores.npz'); w = np.load(f'{SL}/arms/{arm}_weights.npz')
        assert sorted(sc.files) == [f'r{r}_K5_acq' for r in range(REPS)] and all(sc[k].shape == (16000, 40) for k in sc.files)
        assert len(w.files) == REPS * 2 * 2
        out[arm] = dict(ok=True, n_runs=len(res['runs']), score_keys=sorted(sc.files), n_weight_arrays=len(w.files),
                        trained_per_class_last=res['runs'][-1]['trained_per_class'][-5:])
    out['wall_s']['ncm_aug'] = run([f'{HERE}/ncm_aug.py', FEAT, '--repeats', str(REPS), '--cases', CASES,
                                    '--out-dir', f'{SL}/host'], f'{DRY}/logs/ncm_aug.log')
    res = json.load(open(f'{SL}/host/host_aug_ncm.json'))
    assert res['config']['readouts'] == ['ncm'] and res['config']['standin']
    check_runs(res, Z, meta, ['ncm'])
    # same shots as the F_sw run of the same repeat (V7: repeat r uses the same shots in every arm)
    fsw = json.load(open(f'{SL}/arms/F_sw.json'))
    assert [r['shots'] for r in res['runs']] == [r['shots'] for r in fsw['runs']]
    sc = np.load(f'{SL}/host/host_aug_ncm_scores.npz')
    assert sorted(sc.files) == [f'ncm__r{r}_K5_acq' for r in range(REPS)]
    out['ncm_aug'] = dict(ok=True, n_runs=len(res['runs']), score_keys=sorted(sc.files), shots_equal_F_sw=True)
    out['outcome'] = 'PASS: slice builds, F_sw / F1_sw (frozen fscil_chip_v7.py, --require-freeze) and NCM(aug) run and parse'
    vc.atomic_json(f'{DRY}/DRYRUN_RESULT.json', out)
    print(out['outcome'], flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
