"""V7 fizibilite, kontrol 1-3 (yalniz sentetik rastgele ikili veri; gercek veri/test etiketi OKUNMAZ).
1) AkidaUnsupervised edge ogrenmesi eslenmemis (yazilim) modelde calisiyor mu, donanimla ayni agirlik/potansiyeli veriyor mu?
2) compile sonrasi baslangic agirliklari rastgele mi, deterministik mi, eslemede korunuyor mu?
3) forward noron-bazinda potansiyel veriyor mu (maskeli okuma icin)?
Kullanim: check_learning.py OUT.json [--tag X]"""
import os, sys, json, time, hashlib
import numpy as np
import akida
from akida import InputData, FullyConnected, AkidaUnsupervised

OUT = sys.argv[1]
DIM, NC, NPS, P_ON, LC = 2048, 40, 10, 0.10, 0.1
H = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
X4 = lambda F: np.ascontiguousarray(F.reshape(len(F), 1, 1, DIM).astype(np.uint8))
r = np.random.default_rng(20261006)
proto = (r.random((NC, DIM)) < P_ON).astype(np.uint8)


def noisy(c, n):
    Z = np.repeat(proto[c][None], n, 0)
    Z = np.where(r.random(Z.shape) < 0.2, 0, Z)                      # %20 aktif bit dusur
    Z = np.where(r.random(Z.shape) < 0.02, 1, Z)                     # %2 rastgele bit ekle
    return Z.astype(np.uint8)


Xtr = np.concatenate([noisy(c, NPS) for c in range(NC)]); ytr = np.repeat(np.arange(NC), NPS).astype(np.int32)
pm = r.permutation(len(Xtr)); Xtr, ytr = Xtr[pm], ytr[pm]
Xq = np.concatenate([np.concatenate([noisy(c, 5) for c in range(NC)]), (r.random((200, DIM)) < P_ON).astype(np.uint8)])
W = int(np.floor(1.2 * np.median(Xtr.sum(1))))
dev = akida.devices()[0]
res = {'akida': akida.__version__, 'device': str(dev.version), 'device_ip': str(dev.ip_version), 'DIM': DIM, 'NC': NC,
       'n_train': int(len(Xtr)), 'n_query': int(len(Xq)), 'W': W, 'LC': LC, 'data_sha': H(Xtr), 'cases': {}}


def build(npc, hw=False, w0=None):
    m = akida.Model()
    m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
    m.add(FullyConnected(units=NC * npc, activation=False, name='edge'))
    m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC))
    if w0 is not None:
        m.layers[-1].set_variable('weights', w0)
    if hw:
        m.map(dev, hw_only=True)
    return m


V = lambda m, k: np.array(m.layers[-1].get_variable(k))
backend = lambda m: [str(s.backend).split('.')[-1] for s in m.sequences]

for npc in (1, 2):
    c = {}
    # ---- kontrol 2: baslangic agirliklari ----
    s1, s2 = build(npc), build(npc)
    w1, w2 = V(s1, 'weights'), V(s2, 'weights')
    np.random.seed(0); s3 = build(npc); np.random.seed(0); s4 = build(npc)
    hfresh = build(npc, hw=True); wh = V(hfresh, 'weights')
    c['init'] = {'shape': list(w1.shape), 'dtype': str(w1.dtype), 'values': np.unique(w1).tolist(),
                 'ones_per_neuron_min_max': [int(w1.reshape(DIM, -1).sum(0).min()), int(w1.reshape(DIM, -1).sum(0).max())],
                 'sw_vs_sw_same_process_identical': bool((w1 == w2).all()),
                 'sw_vs_sw_identical_after_np_seed': bool((V(s3, 'weights') == V(s4, 'weights')).all()),
                 'hw_fresh_vs_sw_identical': bool((wh == w1).all()),
                 'frac_bits_equal_sw_sw': float((w1 == w2).mean()),
                 'sha_sw1': H(w1), 'sha_hw_fresh': H(wh),
                 'threshold_learning_init_unique': np.unique(V(s1, 'threshold_learning')).tolist(),
                 'backend_unmapped': backend(s1), 'backend_mapped': backend(hfresh)}
    # ---- kontrol 3: on-fit noron potansiyelleri ----
    P0 = s1.forward(X4(Xq[:4]))
    c['forward_pre_fit'] = {'shape': list(P0.shape), 'dtype': str(P0.dtype)}
    # ---- kontrol 1: ayni baslangicla SW vs HW ----
    w0 = V(s1, 'weights')
    sw = build(npc, w0=w0); hw = build(npc, hw=True, w0=w0)
    c['hw_init_preserved_after_set_and_map'] = bool((V(hw, 'weights') == w0).all())
    t0 = time.perf_counter(); sw.fit(X4(Xtr), ytr); t_sw = time.perf_counter() - t0
    t0 = time.perf_counter(); hw.fit(X4(Xtr), ytr); t_hw = time.perf_counter() - t0
    Wsw, Whw = V(sw, 'weights'), V(hw, 'weights'); Tsw, Thw = V(sw, 'threshold_learning'), V(hw, 'threshold_learning')
    t0 = time.perf_counter(); Psw = sw.forward(X4(Xq)).reshape(len(Xq), -1).astype(np.int64); tf_sw = time.perf_counter() - t0
    t0 = time.perf_counter(); Phw = hw.forward(X4(Xq)).reshape(len(Xq), -1).astype(np.int64); tf_hw = time.perf_counter() - t0
    G = lambda P: P.reshape(len(P), NC, npc).max(2)
    trained_sw = int((Tsw.ravel() > 0).sum()); changed = int((Wsw != w0).any(axis=(0, 1, 2)).sum())
    c['sw_vs_hw_same_init'] = {
        'weights_identical': bool((Wsw == Whw).all()), 'weights_bit_agreement': float((Wsw == Whw).mean()),
        'neurons_with_identical_weights': int((Wsw == Whw).all(axis=(0, 1, 2)).sum()), 'n_neurons': NC * npc,
        'threshold_learning_identical': bool((Tsw == Thw).all()),
        'neurons_changed_by_fit_sw': changed, 'neurons_threshold_learning_gt0_sw': trained_sw,
        'potentials_identical': bool((Psw == Phw).all()), 'potential_max_abs_diff': int(np.abs(Psw - Phw).max()),
        'argmax_neuron_agreement': float((Psw.argmax(1) == Phw.argmax(1)).mean()),
        'argmax_groupmax_agreement': float((G(Psw).argmax(1) == G(Phw).argmax(1)).mean()),
        'potential_dtype_shape_hw': [str(Phw.dtype), list(Phw.shape)],
        'potential_range_hw': [int(Phw.min()), int(Phw.max())],
        't_fit_400_sw_s': t_sw, 't_fit_400_hw_s': t_hw, 't_fwd_400_sw_s': tf_sw, 't_fwd_400_hw_s': tf_hw}
    # potansiyel = W . x mi? (maskeli okuma icin yorumlanabilirlik)
    dot = Xq.astype(np.int64) @ Wsw.reshape(DIM, -1).astype(np.int64)
    c['sw_potential_equals_binary_dot'] = bool((dot == Psw).all())
    c['sw_potential_vs_dot_max_abs_diff'] = int(np.abs(dot - Psw).max())
    # ---- dogal kosul: her biri kendi rastgele baslangiciyla ----
    swn, hwn = build(npc), build(npc, hw=True)
    swn.fit(X4(Xtr), ytr); hwn.fit(X4(Xtr), ytr)
    Pa, Pb = swn.forward(X4(Xq)).reshape(len(Xq), -1), hwn.forward(X4(Xq)).reshape(len(Xq), -1)
    c['sw_vs_hw_independent_init'] = {'weights_identical': bool((V(swn, 'weights') == V(hwn, 'weights')).all()),
                                      'argmax_groupmax_agreement': float((G(Pa).argmax(1) == G(Pb).argmax(1)).mean())}
    # ---- fit toplu cagri vs ornek-ornek (SW) ----
    sb = build(npc, w0=w0)
    for i in range(len(Xtr)):
        sb.fit(X4(Xtr[i:i + 1]), ytr[i:i + 1])
    c['sw_batch_vs_per_sample_weights_identical'] = bool((V(sb, 'weights') == Wsw).all())
    # ---- SW'de ogren, agirliklari HW'ye kopyala, HW'de cikarim ----
    hc = build(npc, hw=False); hc.layers[-1].set_variable('weights', Wsw)
    for k in ('threshold', 'act_step'):
        hc.layers[-1].set_variable(k, V(sw, k))
    hc.map(dev, hw_only=True)
    Pc = hc.forward(X4(Xq)).reshape(len(Xq), -1).astype(np.int64)
    c['sw_learn_copy_to_hw_potentials_identical'] = bool((Pc == Psw).all())
    # ---- predict (float) ----
    try:
        pr = hw.predict(X4(Xq[:4])); c['predict_hw'] = {'ok': True, 'shape': list(pr.shape), 'dtype': str(pr.dtype)}
    except Exception as e:
        c['predict_hw'] = {'ok': False, 'err': repr(e)[:200]}
    res['cases'][f'npc{npc}'] = c
    print(f'[npc{npc}]', json.dumps(c['sw_vs_hw_same_init']), flush=True)

# ---- V7 olcekli ogrenme zamani: 35 taban x 200 + 5 yeni x 10, npc=2 ----
Xb = (r.random((7000, DIM)) < P_ON).astype(np.uint8); yb = (np.arange(7000) % 35).astype(np.int32)
NC_s = NC; NC = 40
for hwflag in (False, True):
    m = build(2, hw=hwflag); t0 = time.perf_counter(); m.fit(X4(Xb), yb); t = time.perf_counter() - t0
    t1 = time.perf_counter(); m.forward(X4(Xb)); tf_ = time.perf_counter() - t1
    res[f'scale_fit7000_{"hw" if hwflag else "sw"}_s'] = t; res[f'scale_fwd7000_{"hw" if hwflag else "sw"}_s'] = tf_
print('[scale]', {k: v for k, v in res.items() if k.startswith('scale')}, flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
print('wrote', OUT)
