"""V7-E2 (exploratory addendum, CPU-busy control for V7-E): board-level power of the chip path against one busy host core.
Protocol: docs/paper/evidence/v7_addendum/energy2/ADDENDUM_V7_E2.md.

V7-E found that during chip calls about one host core was busy (all-core busy 0.156 against 0.039 idle), so the chip
path's rise in board power (about 1.05 W) could not be attributed to the card. This run repeats the three chip workloads
of V7-E unchanged (ve_energy.Workload, same data, same build) and adds one control workload:

  spin1   a single-threaded pure-Python busy loop; one call = 0.25 s of spinning (no chip, no numpy)

Same block design as V7-E: R rounds, the workloads in a seeded random order, idle, A1, idle, A2, ..., idle; idle = this
process asleep with a chip model mapped. Every call is logged (t0, t1) on CLOCK_MONOTONIC. Nothing is analysed here."""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v7_common as vc
import ve_energy as ve

WORKLOADS = ['chip_base', 'chip_inc', 'chip_infer', 'spin1']
SPIN_S = 0.25


def spin(dt=SPIN_S):
    t_end = time.perf_counter() + dt; n = 0
    while time.perf_counter() < t_end:
        n += 1
    return n


class Spin:
    name = 'spin1'; pre = None
    setup = staticmethod(lambda: None)
    call = staticmethod(spin)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('features'); ap.add_argument('--out', required=True)
    ap.add_argument('--rounds', type=int, default=6); ap.add_argument('--active-s', type=float, default=60.0)
    ap.add_argument('--idle-s', type=float, default=45.0); ap.add_argument('--seed', type=int, default=20271114)
    ap.add_argument('--workloads', default=','.join(WORKLOADS))
    A = ap.parse_args(argv)
    import akida
    dev = akida.devices()[0]
    ctx = ve.Ctx(A.features); names = A.workloads.split(',')
    f = open(A.out, 'a', buffering=1)
    log = lambda d: f.write(json.dumps({'t_ns': time.monotonic_ns(), **d}) + '\n')
    log(dict(ev='start', args=vars(A), ident=ctx.ident, akida=akida.__version__, device=str(dev),
             script_sha256=vc.sha256_file(__file__), ve_energy_sha256=vc.sha256_file(ve.__file__), spin_s=SPIN_S))
    ve.sanity(ctx, dev, log)
    rng = np.random.default_rng(A.seed)
    idle_m = ve.build(ctx, 'hw', dev)   # configured and ready during idle, as in V7-E

    def idle(r, k):
        log(dict(ev='idle_start', round=r, k=k)); time.sleep(A.idle_s); log(dict(ev='idle_end', round=r, k=k))

    for r in range(A.rounds):
        order = [names[i] for i in rng.permutation(len(names))]
        log(dict(ev='round', round=r, order=order))
        for k, name in enumerate(order):
            idle(r, k)
            w = Spin() if name == 'spin1' else ve.Workload(name, ctx, dev)
            w.setup()
            log(dict(ev='active_start', round=r, k=k, w=name, cpu=os.sched_getaffinity(0) and sorted(os.sched_getaffinity(0))))
            t_end = time.monotonic() + A.active_s; n = 0
            while time.monotonic() < t_end:
                if w.pre:
                    w.pre()
                t0 = time.monotonic_ns(); w.call(); t1 = time.monotonic_ns(); n += 1
                if w.pre or n <= 3 or name.endswith('_inc'):
                    log(dict(ev='call', round=r, w=name, t0=t0, t1=t1, n=n))
            log(dict(ev='active_end', round=r, k=k, w=name, n_calls=n))
        idle(r, len(order))
    del idle_m
    log(dict(ev='done'))


if __name__ == '__main__':
    main()
