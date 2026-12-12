"""V7 fizibilite, kontrol 1 ek: ayni baslangic + ayni veri ile ogrenme deterministik mi (SW-SW, HW-HW, SW-HW)?
Yalniz sentetik veri. Fark varsa: dagilimsal esdegerlik (agirlik-prototip ortusmesi) raporlanir.
Kullanim: check_determinism.py OUT.json"""
import sys, json
import numpy as np
import akida
from akida import InputData, FullyConnected, AkidaUnsupervised

OUT = sys.argv[1]
DIM, NC, NPS, P_ON, LC, REP = 2048, 40, 10, 0.10, 0.1, 4
X4 = lambda F: np.ascontiguousarray(F.reshape(len(F), 1, 1, DIM).astype(np.uint8))
r = np.random.default_rng(20261006)
proto = (r.random((NC, DIM)) < P_ON).astype(np.uint8)


def noisy(c, n):
    Z = np.repeat(proto[c][None], n, 0)
    Z = np.where(r.random(Z.shape) < 0.2, 0, Z); Z = np.where(r.random(Z.shape) < 0.02, 1, Z)
    return Z.astype(np.uint8)


Xtr = np.concatenate([noisy(c, NPS) for c in range(NC)]); ytr = np.repeat(np.arange(NC), NPS).astype(np.int32)
pm = r.permutation(len(Xtr)); Xtr, ytr = Xtr[pm], ytr[pm]
Xq = np.concatenate([np.concatenate([noisy(c, 5) for c in range(NC)]), (r.random((200, DIM)) < P_ON).astype(np.uint8)])
W = int(np.floor(1.2 * np.median(Xtr.sum(1))))
dev = akida.devices()[0]


def build(npc, hw, w0):
    m = akida.Model()
    m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
    m.add(FullyConnected(units=NC * npc, activation=False, name='edge'))
    m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC))
    m.layers[-1].set_variable('weights', w0)
    if hw: m.map(dev, hw_only=True)
    return m


V = lambda m, k: np.array(m.layers[-1].get_variable(k))
res = {'W': W, 'REP': REP, 'cases': {}}
for npc in (1, 2):
    m0 = akida.Model(); m0.add(InputData(input_shape=(1, 1, DIM), input_bits=1)); m0.add(FullyConnected(units=NC * npc, activation=False))
    m0.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC)); w0 = V(m0, 'weights')
    out = {}
    for tag, hw in (('sw', False), ('hw', True)):
        Ws, Ps, Ts = [], [], []
        for k in range(REP):
            m = build(npc, hw, w0); m.fit(X4(Xtr), ytr)
            Ws.append(V(m, 'weights').reshape(DIM, -1)); Ts.append(V(m, 'threshold_learning').ravel())
            Ps.append(m.forward(X4(Xq)).reshape(len(Xq), -1).astype(np.int64))
        cls = np.arange(NC * npc) // npc
        ovl = [float(np.mean([(Wk[:, u] & proto[cls[u]]).sum() / Wk[:, u].sum() for u in range(NC * npc)])) for Wk in Ws]
        out[tag] = {'repeats_weights_identical': [bool((Ws[0] == Ws[k]).all()) for k in range(1, REP)],
                    'repeats_potentials_identical': [bool((Ps[0] == Ps[k]).all()) for k in range(1, REP)],
                    'repeats_threshold_learning_identical': [bool((Ts[0] == Ts[k]).all()) for k in range(1, REP)],
                    'mean_frac_learned_weights_in_class_prototype': ovl,
                    'hw_potential_equals_binary_dot': [bool(((Xq.astype(np.int64) @ Ws[k].astype(np.int64)) == Ps[k]).all()) for k in range(REP)]}
        out[tag + '_W'] = Ws; out[tag + '_P'] = Ps; out[tag + '_T'] = Ts
    G = lambda P: P.reshape(len(P), NC, npc).max(2).argmax(1)
    out['sw_vs_hw'] = {'weights_identical_rep0': bool((out['sw_W'][0] == out['hw_W'][0]).all()),
                       'weights_bit_agreement_rep0': float((out['sw_W'][0] == out['hw_W'][0]).mean()),
                       'threshold_learning_identical_rep0': bool((out['sw_T'][0] == out['hw_T'][0]).all()),
                       'groupmax_argmax_agreement_rep0': float((G(out['sw_P'][0]) == G(out['hw_P'][0])).mean()),
                       'groupmax_argmax_agreement_rep0_classnoisy_queries': float((G(out['sw_P'][0]) == G(out['hw_P'][0]))[:NC * 5].mean()),
                       'groupmax_argmax_agreement_rep0_random_queries': float((G(out['sw_P'][0]) == G(out['hw_P'][0]))[NC * 5:].mean()),
                       'neuron_potential_pearson_rep0': float(np.corrcoef(out['sw_P'][0].ravel(), out['hw_P'][0].ravel())[0, 1]),
                       'threshold_learning_sw_rep0_first8': out['sw_T'][0][:8].tolist(),
                       'threshold_learning_hw_rep0_first8': out['hw_T'][0][:8].tolist()}
    for k in [k for k in out if k.endswith(('_W', '_P', '_T'))]: del out[k]
    res['cases'][f'npc{npc}'] = out
    print(f'[npc{npc}]', json.dumps(out), flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
