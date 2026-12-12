"""V7 fizibilite F2-F5, V7 olceginde (40 sinif x NPC 10 = 400 birim, girdi 2048 bit). YALNIZ SENTETIK veri.
Oturum 0: 35 taban sinif x 160 = 5600 ornek; oturum 1: 5 yeni sinif x K (K=5 -> 25, K=1 -> 5) ornek. Sorgular: 40 x 400 = 16 000
sinif-turevli + 2 000 saf rastgele.
F2: tohumlu baslangic (set_variable) map sonrasi korunuyor mu; ayni init+veri ile 4 HW tekrari ozdes mi; SW-HW ve SW-SW(farkli init) uyumu.
F3: threshold_learning==0 <=> agirligi hic degismemis birim mi; potansiyel == X@W (HW ve SW); sinif basina egitilmis birim; maskeli okuma.
F4: predict_classes(X, num_classes=40) var mi; grup-maks argmax ile uyumu.
F5: SW (ve HW) fit+forward suresi, V7 olcegi.
Kullanim: check_v7_scale.py OUT.json"""
import sys, os, json, time, inspect, hashlib
import numpy as np
import akida
from akida import InputData, FullyConnected, AkidaUnsupervised

OUT = sys.argv[1]
DIM, NC, NPC, NB, NNEW, LC, REP = 2048, 40, 10, 35, 5, 0.1, 4
U = NC * NPC
r = np.random.default_rng(20261007)
# sentetik sinif yapisi: 8 ust sinif prototipi, her sinif ust sinifindan %30 bit yeniden ornekleme (siniflar arasi benzerlik)
sup = (r.random((8, DIM)) < 0.2).astype(np.uint8)
proto = np.empty((NC, DIM), np.uint8)
for c in range(NC):
    m_ = r.random(DIM) < 0.3
    proto[c] = np.where(m_, (r.random(DIM) < 0.2).astype(np.uint8), sup[c % 8])


def noisy(c, n, drop=0.2, add=0.01):
    Z = np.repeat(proto[c][None], n, 0)
    Z = np.where(r.random(Z.shape) < drop, 0, Z); Z = np.where(r.random(Z.shape) < add, 1, Z)
    return Z.astype(np.uint8)


X4 = lambda F: np.ascontiguousarray(F.reshape(len(F), 1, 1, DIM).astype(np.uint8))
Xb = np.concatenate([noisy(c, 160) for c in range(NB)]); yb = np.repeat(np.arange(NB), 160).astype(np.int32)
p = r.permutation(len(Xb)); Xb, yb = Xb[p], yb[p]
Xn5 = np.concatenate([noisy(c, 5) for c in range(NB, NC)]); yn5 = np.repeat(np.arange(NB, NC), 5).astype(np.int32)
Xn1 = Xn5[::5].copy(); yn1 = yn5[::5].copy()
Xq = np.concatenate([noisy(c, 400, drop=0.35, add=0.03) for c in range(NC)]); yq = np.repeat(np.arange(NC), 400)
Xr = (r.random((2000, DIM)) < 0.17).astype(np.uint8)
XQ = np.concatenate([Xq, Xr])
W = int(np.floor(1.2 * np.median(Xb.sum(1))))
dev = akida.devices()[0]
H = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
res = {'akida': akida.__version__, 'device': str(dev.version), 'DIM': DIM, 'NC': NC, 'NPC': NPC, 'units': U, 'W': W,
       'occupancy_base': float(Xb.mean()), 'n_base': int(len(Xb)), 'n_new_K5': int(len(Xn5)), 'n_new_K1': int(len(Xn1)),
       'n_query_class': int(len(Xq)), 'n_query_random': int(len(Xr)), 'LC': LC, 'data_sha': H(Xb)}
print('[setup] W', W, 'occ', res['occupancy_base'], flush=True)


def seeded_init(seed):
    g = np.random.default_rng(seed); w = np.zeros((DIM, U), np.int8)
    for u in range(U): w[g.choice(DIM, W, replace=False), u] = 1
    return w.reshape(1, 1, DIM, U)


def build(hw, w0):
    m = akida.Model()
    m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
    m.add(FullyConnected(units=U, activation=False, name='edge'))
    m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC))
    m.layers[-1].set_variable('weights', w0)
    if hw: m.map(dev, hw_only=True)
    return m


V = lambda m, k: np.array(m.layers[-1].get_variable(k))
G = lambda P: P.reshape(len(P), NC, NPC).max(2)


def run(hw, w0, Xn, yn):
    tm = {}
    t0 = time.perf_counter(); m = build(hw, w0); tm['build_s'] = time.perf_counter() - t0
    pres = bool((V(m, 'weights') == w0).all())
    t0 = time.perf_counter(); m.fit(X4(Xb), yb); tm['fit_base_s'] = time.perf_counter() - t0
    t0 = time.perf_counter(); m.fit(X4(Xn), yn); tm['fit_new_s'] = time.perf_counter() - t0
    t0 = time.perf_counter(); P = m.forward(X4(XQ)).reshape(len(XQ), -1).astype(np.int64); tm['forward_s'] = time.perf_counter() - t0
    tm['total_s'] = sum(tm.values())
    return dict(m=m, P=P, Wt=V(m, 'weights').reshape(DIM, U), T=V(m, 'threshold_learning').ravel(), init_preserved=pres, time=tm)


w0 = seeded_init([2027, 9009, 0, 5]); w0alt = seeded_init([2027, 9010, 0, 5])
res['init_ones_per_unit'] = [int(w0.reshape(DIM, U).sum(0).min()), int(w0.reshape(DIM, U).sum(0).max())]

# ---------------- F2 ----------------
hws = [run(True, w0, Xn5, yn5) for _ in range(REP)]
sws = [run(False, w0, Xn5, yn5) for _ in range(2)]
swalt = run(False, w0alt, Xn5, yn5); hwalt = run(True, w0alt, Xn5, yn5)
nq = len(Xq)


def agree(a, b):
    ga, gb = G(a['P']).argmax(1), G(b['P']).argmax(1)
    return {'weights_bit_agreement': float((a['Wt'] == b['Wt']).mean()),
            'units_identical_weights': int((a['Wt'] == b['Wt']).all(0).sum()),
            'threshold_learning_identical': bool((a['T'] == b['T']).all()),
            'argmax_groupmax_agreement_all': float((ga == gb).mean()),
            'argmax_groupmax_agreement_class_queries': float((ga[:nq] == gb[:nq]).mean()),
            'argmax_groupmax_agreement_class_queries_base': float((ga[:nq] == gb[:nq])[yq < NB].mean()),
            'argmax_groupmax_agreement_class_queries_new': float((ga[:nq] == gb[:nq])[yq >= NB].mean()),
            'argmax_groupmax_agreement_random_queries': float((ga[nq:] == gb[nq:]).mean()),
            'potential_pearson': float(np.corrcoef(a['P'].ravel(), b['P'].ravel())[0, 1])}


res['F2'] = {'hw_init_preserved_after_map': [h['init_preserved'] for h in hws] + [hwalt['init_preserved']],
             'sw_init_preserved': [s['init_preserved'] for s in sws],
             'hw_repeats_weights_identical': [bool((hws[0]['Wt'] == h['Wt']).all()) for h in hws[1:]],
             'hw_repeats_potentials_identical': [bool((hws[0]['P'] == h['P']).all()) for h in hws[1:]],
             'hw_repeats_threshold_learning_identical': [bool((hws[0]['T'] == h['T']).all()) for h in hws[1:]],
             'hw_final_weight_sha': [H(h['Wt']) for h in hws],
             'sw_repeat_identical': bool((sws[0]['Wt'] == sws[1]['Wt']).all() and (sws[0]['P'] == sws[1]['P']).all()),
             'sw_vs_hw_same_init': agree(sws[0], hws[0]),
             'sw_vs_sw_diff_init': agree(sws[0], swalt),
             'hw_vs_hw_diff_init': agree(hws[0], hwalt),
             'sw_vs_hw_same_init_alt': agree(swalt, hwalt)}
F2 = res['F2']
F2['pass'] = bool(all(F2['hw_init_preserved_after_map']) and all(F2['hw_repeats_weights_identical']) and all(F2['hw_repeats_potentials_identical'])
                  and all(F2['hw_repeats_threshold_learning_identical']))
print('[F2]', json.dumps(F2), flush=True)

# ---------------- F3 ----------------
cls = np.arange(U) // NPC


def f3(rr, w_init):
    changed = (rr['Wt'] != w_init.reshape(DIM, U)).any(0); tl = rr['T'] > 0
    dot = XQ.astype(np.int64) @ rr['Wt'].astype(np.int64)
    S = G(rr['P']).astype(float); Pm = np.where(tl[None], rr['P'], np.iinfo(np.int64).min)
    Sm = Pm.reshape(len(XQ), NC, NPC).max(2)
    return {'potential_equals_dot': bool((dot == rr['P']).all()),
            'tl0_equals_unchanged': bool((~tl == ~changed).all()),
            'n_tl_gt0': int(tl.sum()), 'n_changed': int(changed.sum()),
            'n_tl_gt0_but_unchanged': int((tl & ~changed).sum()), 'n_tl0_but_changed': int((~tl & changed).sum()),
            'trained_units_per_class_base_min_max': [int(tl.reshape(NC, NPC)[:NB].sum(1).min()), int(tl.reshape(NC, NPC)[:NB].sum(1).max())],
            'trained_units_per_new_class': tl.reshape(NC, NPC)[NB:].sum(1).tolist(),
            'threshold_learning_range_trained': [int(rr['T'][tl].min()), int(rr['T'][tl].max())] if tl.any() else None,
            'masked_vs_unmasked_argmax_agreement_class_queries': float((Sm.argmax(1) == S.argmax(1))[:nq].mean()),
            'acc_synthetic_unmasked_class_queries': float((S.argmax(1)[:nq] == yq).mean()),
            'acc_synthetic_masked_class_queries': float((Sm.argmax(1)[:nq] == yq).mean())}


hw1 = run(True, w0, Xn1, yn1); sw1 = run(False, w0, Xn1, yn1)
res['F3'] = {'K5_hw': f3(hws[0], w0), 'K5_sw': f3(sws[0], w0), 'K1_hw': f3(hw1, w0), 'K1_sw': f3(sw1, w0),
             'note': 'acc_* are on SYNTHETIC queries only (sanity of masking mechanics), not a result'}
res['F3']['pass'] = bool(all(v['potential_equals_dot'] and v['tl0_equals_unchanged'] for k, v in res['F3'].items() if isinstance(v, dict)))
print('[F3]', json.dumps(res['F3']), flush=True)

# ---------------- F4 ----------------
f4 = {}
for tag, hwf in (('hw', True), ('sw', False)):
    rr = run(hwf, w0, Xn5, yn5); m = rr['m']; d0 = bool((rr['Wt'] == (hws[0] if hwf else sws[0])['Wt']).all())
    d = {'fresh_run_matches_rep0': d0, 'has_predict_classes': hasattr(m, 'predict_classes')}
    if d['has_predict_classes']:
        try: d['signature'] = str(inspect.signature(m.predict_classes))
        except Exception as e: d['signature'] = repr(e)[:100]
        d['doc'] = (m.predict_classes.__doc__ or '')[:600]
        try:
            t0 = time.perf_counter(); pc = np.asarray(m.predict_classes(X4(XQ), num_classes=NC)).ravel(); d['t_s'] = time.perf_counter() - t0
            gm = G(rr['P']); am = gm.argmax(1)
            top = gm == gm.max(1, keepdims=True); d['n_groupmax_ties'] = int((top.sum(1) > 1).sum())
            d['agree_groupmax_argmax_first'] = float((pc == am).mean())
            d['agree_pc_in_groupmax_top_set'] = float(top[np.arange(len(pc)), pc].mean())
            d['agree_groupsum_argmax'] = float((pc == rr['P'].reshape(len(XQ), NC, NPC).sum(2).argmax(1)).mean())
            d['agree_neuron_argmax_div_npc'] = float((pc == rr['P'].argmax(1) // NPC).mean())
            d['pc_dtype_shape'] = [str(np.asarray(m.predict_classes(X4(XQ[:3]), num_classes=NC)).dtype), list(np.asarray(m.predict_classes(X4(XQ[:3]), num_classes=NC)).shape)]
            d['pc_range'] = [int(pc.min()), int(pc.max())]
        except Exception as e:
            d['err'] = repr(e)[:300]
    f4[tag] = d
res['F4'] = f4
print('[F4]', json.dumps(f4), flush=True)

# ---------------- F5 ----------------
res['F5'] = {'sw_K5_times_s': [s['time'] for s in sws], 'hw_K5_times_s': [h['time'] for h in hws],
             'sw_total_max_s': max(s['time']['total_s'] for s in sws), 'hw_total_max_s': max(h['time']['total_s'] for h in hws)}
res['F5']['pass'] = bool(res['F5']['sw_total_max_s'] < 60)
print('[F5]', json.dumps(res['F5']), flush=True)
tmp = OUT + '.tmp'; json.dump(res, open(tmp, 'w'), indent=1); os.replace(tmp, OUT)
print('wrote', OUT, flush=True)
