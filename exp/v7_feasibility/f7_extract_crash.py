"""V7 feasibility F7 (c1 PLAN §5 G2; R24). SYNTHETIC data only. 20 calls of exp/extract_features_v7.py (full mode,
ceiling 0.75) on 1,000 synthetic 128x128 images each, every call a separate process under v7_common.chip_lock(); a call that
dies on a signal (rc < 0) or a timeout is retried (<= 5 tries); rc > 0 is a real error. Records the crash rate per process
start and per call, and ms/img. Trunk: the vendor model cut at spike_generator/relu (same architecture as a B1-ft trunk).
Resumable (the JSON is rewritten atomically after every call). Output: docs/paper/evidence/v7_feasibility/F7.json.
--avoid-cpus 4,5: the parent process (and so every call) runs with CPU affinity excluding these logical CPUs; output F7_pinned.json
(8 Oct: every segfault in the kernel log of this boot and the previous one was on logical CPU 4 or 5, one physical core).
Run: python exp/v7_feasibility/f7_extract_crash.py [N_CALLS] [--avoid-cpus 4,5]"""
import os, sys, json, time, shutil, subprocess
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, EXP)
import numpy as np
import v7_common as vc
import v7_data as vd

AVOID = sorted(int(c) for c in sys.argv[sys.argv.index('--avoid-cpus') + 1].split(',')) if '--avoid-cpus' in sys.argv else []
if AVOID:
    os.sched_setaffinity(0, set(range(os.cpu_count())) - set(AVOID))
OUT = f'{vc.REPO}/docs/paper/evidence/v7_feasibility/F7{"_pinned" if AVOID else ""}.json'
N_CALLS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20
BASE = f'{vc.RUNS}/tmp/f7'; RD = f'{BASE}/EOC_f0'


def setup():
    if not os.path.exists(f'{RD}/B1ft/model_quant_trunk.h5'):
        p = vd.run_signal_retry([vd.PY, '-c', f'''import sys, os; sys.path.insert(0, {EXP!r})
import pt_finetune_v7 as pf
q, m, trunk = pf.build(35, 0); os.makedirs({RD!r} + "/B1ft", exist_ok=True); trunk.save({RD!r} + "/B1ft/model_quant_trunk.h5")'''],
                           env=vd.env(), capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-1500:]
    if not os.path.exists(f'{RD}/arrays.npz'):
        r = np.random.default_rng(77)
        vc.atomic_npz(f'{RD}/arrays.npz', Xtr=r.integers(0, 256, (1000, 128, 128, 1), dtype=np.uint8),
                      ytr=(np.arange(1000) % 35).astype(np.int32), tr_az=r.choice(np.arange(0, 360, 5), 1000).astype(np.int32))
        vc.atomic_json(f'{RD}/arrays.meta.json', dict(kind='fold', fold=0, seed=vc.fold_seed(0), base_types=[f'B{i}' for i in range(35)],
                                                       new_types=[], synthetic=True))


def main():
    setup()
    res = json.load(open(OUT)) if os.path.exists(OUT) else dict(check='F7', synthetic=True, n_images_per_call=1000, ceil=0.75, calls=[],
                                                                  avoid_cpus=AVOID, affinity=sorted(os.sched_getaffinity(0)))
    while len(res['calls']) < N_CALLS:
        i = len(res['calls']); feat = f'{BASE}/feat_{i}'; shutil.rmtree(feat, ignore_errors=True); att = []
        for t in range(5):
            t0 = time.time()
            try:
                rc = subprocess.run([vd.PY, f'{EXP}/extract_features_v7.py', RD, '--ceil', '0.75', '--out', f'{feat}/f.npz'],
                                    cwd=vc.REPO, env=vd.env(), capture_output=True, text=True, timeout=1800).returncode
            except subprocess.TimeoutExpired:
                rc = 124
            att.append(dict(rc=rc, wall_s=round(time.time() - t0, 1), loadavg=os.getloadavg()[0]))
            if rc == 0 or (rc > 0 and rc != 124):
                break
        call = dict(call=i, attempts=att, ok=att[-1]['rc'] == 0)
        if call['ok']:
            meta = json.load(open(f'{feat}/f.json'))
            call.update(ms_per_img=meta['ms_per_img'], passes=meta['passes'], n=meta['n_chip_images'])
        shutil.rmtree(feat, ignore_errors=True)
        res['calls'].append(call)
        A = [a for c in res['calls'] for a in c['attempts']]
        res['summary'] = dict(n_calls=len(res['calls']), n_process_starts=len(A), n_signal_crashes=sum(a['rc'] < 0 for a in A),
                              n_timeouts=sum(a['rc'] == 124 for a in A), n_real_errors=sum(a['rc'] > 0 and a['rc'] != 124 for a in A),
                              crash_rate_per_process=sum(a['rc'] < 0 for a in A) / len(A),
                              calls_with_any_crash=sum(any(a['rc'] < 0 for a in c['attempts']) for c in res['calls']) / len(res['calls']),
                              calls_failed=sum(not c['ok'] for c in res['calls']),
                              ms_per_img_median=float(np.median([c['ms_per_img'] for c in res['calls'] if c['ok']])) if any(c['ok'] for c in res['calls']) else None,
                              wall_s_per_ok_attempt_median=float(np.median([c['attempts'][-1]['wall_s'] for c in res['calls'] if c['ok']])) if any(c['ok'] for c in res['calls']) else None)
        vc.atomic_json(OUT, res)
        print(f'F7 call {i}: rc {[a["rc"] for a in att]}', flush=True)
    res['gate'] = dict(rule='crash rate per call > 0.20 -> add batch checkpointing (already present: per-array parts)',
                       crash_rate_per_call=res['summary']['calls_with_any_crash'])
    vc.atomic_json(OUT, res); vc.write_meta(OUT, __file__, sys.argv, 0.0)


if __name__ == '__main__':
    main()
