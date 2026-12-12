"""V7 feasibility F6' (c1 PLAN §5 G2; §4.4). SYNTHETIC data only.
(a) uint8 chunked prep vs the V6 float32 prep path: prepared images and fine-tune-model logits identical on 64 images.
(b) peak RSS of the synthetic 16,800-image prep (5,600 base images + 2 shifted copies, V6 recipe) in a fresh process;
    pass < 15 GB (V6 float32 path: 34.3 GB, bench_finetune_mem.json). Also RSS after 3 fit steps on the uint8 array.
Output: docs/paper/evidence/v7_feasibility/F6p.json. Run: python exp/v7_feasibility/f6p_prep.py [OUT]"""
import os, sys, json, time, subprocess
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, EXP)
import numpy as np
import v7_common as vc
import v7_data as vd

OUT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else f'{vc.REPO}/docs/paper/evidence/v7_feasibility/F6p.json'
CHILD = r'''
import os, sys, json, time; sys.path.insert(0, %r)
os.environ['TF_USE_LEGACY_KERAS'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ['TF_DETERMINISTIC_OPS'] = '1'
import numpy as np, v7_data as vd
X = np.random.default_rng(16).integers(0, 256, (5600, 128, 128, 1), dtype=np.uint8); y = np.arange(5600) %% 35
t0 = time.perf_counter(); Xa, ya = vd.ft_augment(X, y, 0); Xa = vd.prep_uint8(Xa); t = time.perf_counter() - t0
r = dict(n=int(len(Xa)), dtype=str(Xa.dtype), Xa_GB=Xa.nbytes / 1024 ** 3, t_prep_s=t, rss_after_prep_GB=vd.peak_rss_gb())
import pt_finetune_v7 as pf
q, m, trunk = pf.build(35, 0)
t0 = time.perf_counter(); m.fit(Xa, ya, batch_size=32, epochs=1, steps_per_epoch=3, verbose=0); r['t_fit3steps_s'] = time.perf_counter() - t0
r['rss_after_fit3_GB'] = vd.peak_rss_gb(); print('RESULT' + json.dumps(r))
'''


def main():
    import pt_finetune_v7 as pf
    res = dict(check="F6'", synthetic=True, loadavg_start=os.getloadavg())
    X = np.random.default_rng(15).integers(0, 256, (64, 128, 128, 1), dtype=np.uint8)
    A32 = vd.prep_v6(X); A8 = vd.prep_uint8(X, chunk=16)
    q, m, trunk = pf.build(vc.C['N_BASE'], 0)
    l32, l8 = m.predict(A32, verbose=0, batch_size=32), m.predict(A8, verbose=0, batch_size=32)
    res['a'] = dict(n=64, chunk=16, images_identical=bool(np.array_equal(A32, A8.astype(np.float32))),
                    logits_identical=bool(np.array_equal(l32, l8)), logits_max_abs_diff=float(np.abs(l32 - l8).max()),
                    trunk_identical=bool(np.array_equal(trunk.predict(A32, verbose=0), trunk.predict(A8, verbose=0))))
    p = vd.run_signal_retry([vd.PY, '-c', CHILD % EXP], env=vd.env(), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    res['b'] = json.loads([l for l in p.stdout.splitlines() if l.startswith('RESULT')][-1][6:])
    res['b']['v6_float32_path_rss_GB'] = 34.28
    res['pass'] = bool(res['a']['images_identical'] and res['a']['logits_identical'] and res['b']['rss_after_prep_GB'] < 15)
    res['loadavg_end'] = os.getloadavg()
    vc.atomic_json(OUT, res); vc.write_meta(OUT, __file__, sys.argv, 0.0)
    print(f"F6' pass={res['pass']} rss_after_prep_GB={res['b']['rss_after_prep_GB']:.2f}", flush=True)


if __name__ == '__main__':
    main()
