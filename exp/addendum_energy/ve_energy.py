"""V7-E (exploratory addendum): board-level energy of learning and inference on the Arduino VENTUNO Q.
Protocol: docs/paper/evidence/v7_addendum/energy/PROTOCOL_V7E.md. Fold 0, repeat 0, K = 5, step case, acq shots,
augmented presentation (the primary configuration of V7). Nine workloads, each a 'call' repeated for one active block:

  chip_base   F rule base session on the AKD1500 (5,600 vectors; fresh model mapped before each call, outside the call)
  chip_inc    F rule incremental session on the AKD1500 (125 presented vectors), repeated on the model after one base fit
  chip_infer  on-chip forward of the 16,000 test_30 vectors + host group-max argmax
  sw_base     the same base session in the akida software backend on the ARM CPU (F_sw)
  sw_inc      the same incremental session in the software backend
  cpu_infer   the rule's readout on the ARM CPU as in V7 scoring: X@W (float32 BLAS) + group max + argmax
  ncm_base    NCM base session: 35 class means of the 5,600 vectors, L2-normalised (float64, as host_baselines_v7)
  ncm_inc     NCM incremental session: 5 class means of the 125 presented vectors (shots + copies)
  ncm_infer   cosine scores of the 16,000 normalised test vectors against 40 means + argmax

Design: R rounds; per round the workloads in a seeded random order, the sequence idle, A1, idle, A2, ..., idle.
Idle = this process asleep with the chip model mapped (configured and ready, NeuroBench). Every call's start and end
are logged with CLOCK_MONOTONIC; the separate sampler logs board-input power on the same clock. Nothing is analysed
here (ve_analyze.py does that)."""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v7_common as vc

C = vc.C
WORKLOADS = ['chip_base', 'chip_inc', 'chip_infer', 'sw_base', 'sw_inc', 'cpu_infer', 'ncm_base', 'ncm_inc', 'ncm_infer']


def nz(M):
    M = np.asarray(M, np.float64)
    return M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-12)


class Ctx:
    def __init__(self, feat):
        Z = dict(np.load(feat)); meta = json.load(open(feat[:-4] + '.json'))
        self.NB, self.NN = meta['n_base'], meta['n_new']; self.NC = self.NB + self.NN
        self.Ftr, self.ytr, self.Fte = Z['Ftr'], Z['ytr'], Z['Fte']; self.DIM = self.Ftr.shape[1]
        seed, rep, K = meta['seed'], 0, C['PRIMARY_K']
        self.W = meta['W_vendor']; self.NPC = C['NPC_F']; self.U = self.NC * self.NPC
        NEW = list(range(self.NB, self.NC))
        sh = {c + self.NB: v for c, v in vc.shots(Z['ynp'], Z['pool_az'], seed, rep, K, 'acq').items()}
        sess = vc.sessions_for('step', seed, rep, NEW)[0]
        idx = np.concatenate([sh[c] for c in sess])
        items = vc.presentation(idx, True, vc.present_stream(seed, rep, K, 'step', 1), C['N_COPIES'])
        self.Xs = np.stack([Z['Fnp'][i] if j < 0 else Z['Fnp_aug'][i, j] for i, j in items])
        self.ys = np.array([self.NB + int(Z['ynp'][i]) for i, _ in items], np.int32)
        self.pm = vc.base_order(seed, rep, len(self.Ftr))
        self.w0 = vc.seeded_init(self.DIM, self.U, self.W, vc.init_stream(seed, rep, K, 'step'))
        self.X4 = lambda F: np.ascontiguousarray(F.reshape(len(F), 1, 1, self.DIM).astype(np.uint8))
        self.Xtr4, self.ytr_p = self.X4(self.Ftr[self.pm]), self.ytr[self.pm].astype(np.int32)
        self.Xs4, self.Xte4 = self.X4(self.Xs), self.X4(self.Fte)
        self.chk = vc.chip_check_idx(seed, len(self.Fte))
        self.ident = dict(fold=meta['fold'], seed=seed, rep=rep, K=K, n_base_vectors=len(self.Ftr),
                          n_inc_vectors=len(self.Xs), n_test=len(self.Fte), W=self.W, U=self.U, DIM=self.DIM,
                          features_sha256=vc.sha256_file(feat))


def build(ctx, backend, dev):
    import akida
    from akida import InputData, FullyConnected, AkidaUnsupervised
    m = akida.Model()
    m.add(InputData(input_shape=(1, 1, ctx.DIM), input_bits=1, name='in'))
    m.add(FullyConnected(units=ctx.U, activation=False, name='edge'))
    m.compile(optimizer=AkidaUnsupervised(num_weights=ctx.W, num_classes=ctx.NC, learning_competition=C['LC']))
    m.layers[-1].set_variable('weights', ctx.w0)
    if backend == 'hw':
        m.map(dev, hw_only=True)
        assert len(m.sequences) == 1 and len(m.sequences[0].passes) == 1
    else:
        assert m.device is None
    return m


def weights(ctx, m):
    return np.asarray(m.layers[-1].get_variable('weights')).reshape(ctx.DIM, ctx.U)


def group_argmax(ctx, P):
    return np.asarray(P, np.float32).reshape(len(P), ctx.NC, ctx.NPC).max(2).argmax(1)


class Workload:
    """setup(): before the active block, untimed. pre(): before each call, untimed (None if calls run back to back).
    call(): the timed unit of work."""
    def __init__(self, name, ctx, dev):
        self.name, self.ctx, self.dev = name, ctx, dev; self.m = None; self.pre = None
        backend = 'hw' if name.startswith('chip') else 'sw'
        if name in ('chip_base', 'sw_base'):
            self.pre = lambda: setattr(self, 'm', build(ctx, backend, dev))
            self.call = lambda: self.m.fit(ctx.Xtr4, ctx.ytr_p)
        elif name in ('chip_inc', 'sw_inc'):
            self.setup = lambda: self._base(backend)
            self.call = lambda: self.m.fit(ctx.Xs4, ctx.ys)
        elif name == 'chip_infer':
            self.setup = lambda: self._base('hw')
            self.call = lambda: group_argmax(ctx, np.asarray(self.m.forward(ctx.Xte4)).reshape(len(ctx.Fte), ctx.U))
        elif name == 'cpu_infer':
            self.setup = lambda: self._base('sw', keep_w=True)
            self.call = lambda: group_argmax(ctx, ctx.Fte.astype(np.float32) @ self.Wt)
        elif name == 'ncm_base':
            self.call = lambda: nz(np.stack([ctx.Ftr[ctx.ytr == c].mean(0) for c in range(ctx.NB)]))
        elif name == 'ncm_inc':
            self.call = lambda: nz(np.stack([ctx.Xs[ctx.ys == c].mean(0) for c in range(ctx.NB, ctx.NC)]))
        elif name == 'ncm_infer':
            self.setup = lambda: setattr(self, 'P', nz(np.stack([ctx.Ftr[ctx.ytr == c].mean(0) for c in range(ctx.NB)]
                                                               + [ctx.Xs[ctx.ys == c].mean(0) for c in range(ctx.NB, ctx.NC)])))
            self.call = lambda: (nz(ctx.Fte) @ self.P.T).argmax(1)
        if not hasattr(self, 'setup'):
            self.setup = lambda: None

    def _base(self, backend, keep_w=False):
        self.m = build(self.ctx, backend, self.dev); self.m.fit(self.ctx.Xtr4, self.ctx.ytr_p)
        if keep_w:
            self.m.fit(self.ctx.Xs4, self.ctx.ys); self.Wt = weights(self.ctx, self.m).astype(np.float32)


def sanity(ctx, dev, log):
    """Outside all blocks: the chip learns and its on-chip forward equals host X@W on the V7 check subset."""
    m = build(ctx, 'hw', dev); m.fit(ctx.Xtr4, ctx.ytr_p); m.fit(ctx.Xs4, ctx.ys)
    Wt = weights(ctx, m)
    Pc = np.asarray(m.forward(ctx.Xte4[ctx.chk])).reshape(len(ctx.chk), ctx.U).astype(np.int64)
    Ph = vc.potentials(ctx.Fte[ctx.chk], Wt).astype(np.int64)
    ok = bool(np.array_equal(Pc, Ph)); changed = int((Wt != ctx.w0.reshape(ctx.DIM, ctx.U)).any(0).sum())
    log(dict(ev='sanity', chip_forward_equals_host=ok, changed_units=changed))
    if not ok or changed == 0:
        raise SystemExit('sanity check failed')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('features'); ap.add_argument('--out', required=True)
    ap.add_argument('--rounds', type=int, default=5); ap.add_argument('--active-s', type=float, default=60.0)
    ap.add_argument('--idle-s', type=float, default=45.0); ap.add_argument('--seed', type=int, default=20271112)
    ap.add_argument('--workloads', default=','.join(WORKLOADS))
    A = ap.parse_args(argv)
    import akida
    dev = akida.devices()[0]
    ctx = Ctx(A.features); names = A.workloads.split(',')
    f = open(A.out, 'a', buffering=1)
    log = lambda d: f.write(json.dumps({'t_ns': time.monotonic_ns(), **d}) + '\n')
    log(dict(ev='start', args=vars(A), ident=ctx.ident, akida=akida.__version__, device=str(dev),
             script_sha256=vc.sha256_file(__file__)))
    sanity(ctx, dev, log)
    rng = np.random.default_rng(A.seed)
    # Map one chip model for the idle blocks (configured and ready, NeuroBench).
    idle_m = build(ctx, 'hw', dev)

    def idle(r, k):
        log(dict(ev='idle_start', round=r, k=k)); time.sleep(A.idle_s); log(dict(ev='idle_end', round=r, k=k))

    for r in range(A.rounds):
        order = [names[i] for i in rng.permutation(len(names))]
        log(dict(ev='round', round=r, order=order))
        for k, name in enumerate(order):
            idle(r, k)
            w = Workload(name, ctx, dev); w.setup()
            log(dict(ev='active_start', round=r, k=k, w=name)); t_end = time.monotonic() + A.active_s; n = 0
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
