"""VERIFIER (independent of exp/v7_posthoc_gap_calib.py): P2-7 pseudo-split scores, base data only.
Runs in /home/umut/DEV/neuromorphic/venv (akida software backend; never lists or maps a device).
Re-derives the D-TUNE pseudo split by hand, cross-checks it against rule_core.pseudo_split AND the saved
runs_v7/EOC_f*/host/host_tuning.json, builds the rule with its own akida code (registered config: LC 0.1, NPC 10,
W = vendor, default plasticity), and its own NCM (binary and continuous). Writes pseudo_scores_f{f}.npz next to this file."""
import os, sys, json
import numpy as np
REPO = '/home/umut/DEV/Radar-Classification'
sys.path.insert(0, f'{REPO}/exp'); sys.path.insert(0, f'{REPO}/docs/paper/evidence/review_pubscope/scripts')
import v7_common as vc
OUTD = os.path.dirname(os.path.abspath(__file__))
TUNE = {'Ftr', 'ytr', 'tr_az', 'Fva', 'yva', 'va_az'}


class Guard:
    def __init__(self, p, allowed):
        self.z = np.load(p); self.allowed = allowed; self.read = set()
    def __getitem__(self, k):
        assert k in self.allowed, f'LEAK: tried to read {k}'
        self.read.add(k); return self.z[k]


def nzr(M):
    M = np.asarray(M, np.float64); return M / np.maximum(np.linalg.norm(M, axis=-1, keepdims=True), 1e-12)


def work(f):
    import akida
    from akida import InputData, FullyConnected, AkidaUnsupervised
    meta = json.load(open(f'{vc.RUNS}/EOC_f{f}/feat/f_clite.json')); seed, NB, Wv = meta['seed'], meta['n_base'], meta['W_vendor']
    Z = Guard(f'{vc.RUNS}/EOC_f{f}/feat/f_clite.npz', TUNE)
    Ftr, ytr, tr_az, Fva, yva = Z['Ftr'], Z['ytr'], Z['tr_az'], Z['Fva'], Z['yva']
    chk = {}
    pn = sorted(int(c) for c in vc.stream('pseudo', seed).choice(NB, 5, replace=False)); pb = [c for c in range(NB) if c not in pn]
    lab = np.empty(NB, int); lab[pb] = np.arange(30); lab[pn] = 30 + np.arange(5)
    rb = np.where(np.isin(ytr, pb))[0]; rn = np.where(np.isin(ytr, pn))[0]
    shots = []
    for p in range(5):
        sh = vc.shots_acq(lab[ytr[rn]] - 30, tr_az[rn], seed, 1000 + p, 5)
        shots.append({30 + c: [int(rn[i]) for i in v] for c, v in sh.items()})
    yq = lab[yva]
    # structural checks
    chk['n_pb'], chk['n_pn'], chk['n_reps'] = len(pb), len(pn), len(shots)
    chk['shots_per_class'] = sorted({len(v) for s in shots for v in s.values()})
    chk['shot_rows_are_train_rows_of_class'] = all(all(lab[ytr[i]] == c for i in v) for s in shots for c, v in s.items())
    def mingap(az):
        a = list(az); return min(min(abs(x - y) % 360, 360 - abs(x - y) % 360) for i, x in enumerate(a) for y in a[i + 1:])
    chk['min_shot_az_gap_deg'] = float(min(mingap(tr_az[v]) for s in shots for v in s.values()))
    chk['n_queries'] = int(len(yq)); chk['query_classes'] = int(len(np.unique(yq)))
    chk['n_pseudo_base_rows'] = int(len(rb)); chk['ytr_max'] = int(ytr.max()); chk['yva_max'] = int(yva.max())
    # cross-check vs rule_core and the saved host_tuning.json (which the V7 host tuning wrote before the test)
    import rule_core as rc
    d = rc.pseudo_split(f)
    chk['eq_rule_core'] = bool(d['pn'] == pn and all(d['shots'][p] == shots[p] for p in range(5)) and np.array_equal(d['yq'], yq)
                               and np.array_equal(d['rb'], rb))
    T = json.load(open(f'{vc.RUNS}/EOC_f{f}/host/host_tuning.json'))
    chk['eq_host_tuning'] = bool(T['pseudo_new_base_idx'] == pn and T['pseudo_base_idx'] == pb and
                                 all({int(k): v for k, v in T['rows_read']['Ftr_shots'][p].items()} == shots[p] for p in range(5)))
    # rule, registered configuration, software backend (own build)
    DIM = Ftr.shape[1]; NPC = 10; U = NB * NPC
    Xb, yb = Ftr[rb], lab[ytr[rb]].astype(np.int32)
    X4 = lambda F: np.ascontiguousarray(np.asarray(F).reshape(len(F), 1, 1, DIM).astype(np.uint8))
    Srule = []; dev = []
    for p in range(5):
        w0 = vc.seeded_init(DIM, U, Wv, vc.stream('pseudo', seed, 2, p))
        m = akida.Model(); m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
        m.add(FullyConnected(units=U, activation=False, name='edge'))
        opt = AkidaUnsupervised(num_weights=Wv, num_classes=NB, learning_competition=0.1)
        m.compile(optimizer=opt); m.layers[-1].set_variable('weights', w0)
        dev.append(str(m.device)); assert m.device is None
        pm = vc.stream('pseudo', seed, 4, p).permutation(len(Xb)); m.fit(X4(Xb[pm]), yb[pm])
        idx = np.concatenate([shots[p][c] for c in range(30, 35)])
        items = vc.presentation(idx, False, vc.stream('pseudo', seed, 1, p), 4)
        assert all(j == -1 for _, j in items) and len(items) == 25
        rows = [i for i, _ in items]; m.fit(X4(Ftr[rows]), lab[ytr[rows]].astype(np.int32))
        Wt = np.asarray(m.layers[-1].get_variable('weights')).reshape(DIM, U).astype(np.float32)
        P = (Fva.astype(np.float32) @ Wt).reshape(len(Fva), NB, NPC).max(2)
        Srule.append(P.astype(np.float32))
    chk['devices'] = sorted(set(dev)); chk['plasticity'] = [float(opt.initial_plasticity), float(opt.min_plasticity), float(opt.plasticity_decay)]
    # NCM (own)
    def ncm(Xtr, Xva):
        out = []
        for p in range(5):
            mus = [Xtr[rb][lab[ytr[rb]] == c].mean(0) for c in range(30)] + [Xtr[shots[p][c]].mean(0) for c in range(30, 35)]
            out.append((nzr(Xva) @ nzr(np.stack(mus)).T).astype(np.float32))
        return out
    Sn = ncm(Ftr.astype(np.float64), Fva.astype(np.float64))
    Zc = Guard(f'{vc.RUNS}/EOC_f{f}/feat/c_cont.npz', {'Ctr', 'Cva'})
    Sc = ncm(Zc['Ctr'].astype(np.float64), Zc['Cva'].astype(np.float64))
    chk['keys_read'] = sorted(Z.read | Zc.read)
    np.savez_compressed(f'{OUTD}/pseudo_scores_f{f}.npz', rule=np.stack(Srule), ncm=np.stack(Sn), ncm_cont=np.stack(Sc), yq=yq)
    return f, chk


if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(8) as P:
        R = dict(P.map(work, range(8)))
    json.dump({str(k): v for k, v in R.items()}, open(f'{OUTD}/pseudo_checks.json', 'w'), indent=1)
    for f, c in R.items():
        print(f, c)
