"""V7 G2 feasibility F15 + F2' (FINAL_PLAN A11.2; c1 R9, §5 G2). SYNTHETIC data only, recorded, not a gate.
Hard synthetic V7-scale task (35 base x 160, 5 new, NPC 10, W vendor, aug shots K5): hardware fit with
batch_size in {default(0), 1, 8, 32} against the software backend from the same seeded init and order.
Reports weight bit agreement (all units / trained units), threshold_learning identity, group-max argmax agreement
on test queries (all / non-trivial = rows whose top class is not tied), and SW-SW agreement between two inits
(the init-to-init noise scale). Output: docs/paper/evidence/v7_feasibility/F15_F2p.json"""
import os, sys, json
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'v7_tests')]
import numpy as np
import v7_common as vc, fscil_chip_v7 as f, synth_feat

OUT = f'{vc.REPO}/docs/paper/evidence/v7_feasibility/F15_F2p.json'
feat = synth_feat.make(f'{vc.RUNS}/tmp/f15_feat.npz', n_tr=160, n_te=100, drop=0.7, add=0.06, gen_seed=11, mix=0.02)   # hard: host NCM ~0.8 all / ~0.3 new
Z = dict(np.load(feat)); meta = json.load(open(feat[:-4] + '.json'))
NB, NC, DIM, NPC = 35, 40, 2048, 10; U = NC * NPC; W = meta['W_vendor']; seed = meta['seed']
X4 = lambda F: np.ascontiguousarray(F.reshape(len(F), 1, 1, DIM).astype(np.uint8))
import akida
lock = vc.chip_lock(); dev = vc.chip_device()


def train(backend, batch, alt=False, rep=0):
    w0 = vc.seeded_init(DIM, U, W, vc.init_stream(seed, rep, 5, 'step', alt=alt))
    m, _ = f.build(backend, DIM, U, W, NC, w0, False, dev)
    pm = vc.base_order(seed, rep, len(Z['Ftr']))
    kw = {} if batch is None else dict(batch_size=batch)
    m.fit(X4(Z['Ftr'][pm]), Z['ytr'][pm].astype(np.int32), **kw)
    sh = {c + NB: v for c, v in vc.shots(Z['ynp'], Z['pool_az'], seed, rep, 5, 'acq').items()}
    idx = np.concatenate([sh[c] for c in range(NB, NC)])
    items = vc.presentation(idx, True, vc.present_stream(seed, rep, 5, 'step', 1), 4)
    Xs = np.stack([Z['Fnp'][i] if j < 0 else Z['Fnp_aug'][i, j] for i, j in items]); ys = np.array([NB + int(Z['ynp'][i]) for i, _ in items], np.int32)
    m.fit(X4(Xs), ys, **kw)
    Wt, TL = f.readback(m, DIM, U)
    S = vc.group_scores(vc.potentials(Z['Fte'], Wt), NC, NPC, range(NC))
    return dict(Wt=Wt, TL=TL, S=S)


def agree(a, b):
    tr = (a['TL'] > 0) | (b['TL'] > 0); ga, gb = a['S'].argmax(1), b['S'].argmax(1)
    untied = ((a['S'] == a['S'].max(1, keepdims=True)).sum(1) == 1) & ((b['S'] == b['S'].max(1, keepdims=True)).sum(1) == 1)
    new = Z['yte'] >= NB
    return dict(synthetic_acc_a=float((ga == Z['yte']).mean()), synthetic_acc_b=float((gb == Z['yte']).mean()),bit_all=float((a['Wt'] == b['Wt']).mean()), bit_trained_units=float((a['Wt'][:, tr] == b['Wt'][:, tr]).mean()),
                tl_identical=bool(np.array_equal(a['TL'], b['TL'])), argmax_all=float((ga == gb).mean()),
                argmax_nontrivial=float((ga == gb)[untied].mean()), argmax_new_class_rows=float((ga == gb)[new].mean()),
                n_nontrivial=int(untied.sum()))


sw = train('sw', None); sw_alt = train('sw', None, alt=True)
res = dict(W=W, note='synthetic only; accuracy not recorded; hw arm batch size declared = device default (0), as V6',
           sw_vs_sw_alt_init=agree(sw, sw_alt))
for b in (None, 1, 8, 32):
    try:
        hw = train('hw', b)
    except ValueError as e:                     # akida 2.19.3: batch_size 32 raises on both backends (see probe)
        res[f'hw_batch_{b}_error'] = str(e); continue
    res[f'hw_batch_{b if b is not None else "default"}_vs_sw'] = agree(hw, sw)
    if b is None: hw0 = hw
    else: res[f'hw_batch_{b}_vs_hw_default'] = agree(hw, hw0)
vc.atomic_json(OUT, res)
print('written', OUT)
