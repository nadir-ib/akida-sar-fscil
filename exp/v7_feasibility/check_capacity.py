"""V7 fizibilite F1: cip kapasitesi. FC (girdi 2048 bit) + AkidaUnsupervised, units in {40, 400}, num_weights W taramasi.
map(hw_only=True) kabul ediliyor mu, kac sequence / pass, kucuk bir fit+forward calisiyor mu? Kabul edilen en buyuk W ikili aramayla.
Yalniz sentetik veri. Kullanim: check_capacity.py OUT.json"""
import sys, os, json, time
import numpy as np
import akida
from akida import InputData, FullyConnected, AkidaUnsupervised

OUT = sys.argv[1]
DIM, NC, LC = 2048, 40, 0.1
dev = akida.devices()[0]
r = np.random.default_rng(1)
X = (r.random((80, DIM)) < 0.17).astype(np.uint8).reshape(80, 1, 1, DIM); y = (np.arange(80) % NC).astype(np.int32)


def attempt(units, W):
    t0 = time.perf_counter()
    rec = {'units': units, 'W': W}
    try:
        m = akida.Model()
        m.add(InputData(input_shape=(1, 1, DIM), input_bits=1, name='in'))
        m.add(FullyConnected(units=units, activation=False, name='edge'))
        m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC))
    except Exception as e:
        rec.update(ok=False, stage='compile', err=repr(e)[:300]); return rec
    try:
        m.map(dev, hw_only=True)
    except Exception as e:
        rec.update(ok=False, stage='map', err=repr(e)[:300]); return rec
    rec['n_sequences'] = len(m.sequences); rec['passes'] = [len(s.passes) for s in m.sequences]
    rec['backends'] = [str(s.backend).split('.')[-1] for s in m.sequences]
    try:
        m.fit(X, y); P = m.forward(X)
        w = np.array(m.layers[-1].get_variable('weights')).reshape(DIM, units)
        rec['fit_forward_ok'] = True; rec['potential_shape'] = list(P.shape)
        rec['ones_per_unit_min_max'] = [int(w.sum(0).min()), int(w.sum(0).max())]
        rec['pot_eq_dot'] = bool(((X.reshape(80, DIM).astype(np.int64) @ w.astype(np.int64)) == P.reshape(80, -1)).all())
    except Exception as e:
        rec.update(fit_forward_ok=False, err=repr(e)[:300])
    rec['ok'] = bool(rec['n_sequences'] == 1 and all(p == 1 for p in rec['passes']) and rec['backends'] == ['Hardware'] and rec.get('fit_forward_ok'))
    rec['t_s'] = round(time.perf_counter() - t0, 2)
    return rec


res = {'akida': akida.__version__, 'device': str(dev.version), 'DIM': DIM, 'NC': NC, 'grid': [], 'max_W': {}}
for units in (40, 400):
    for W in (240, 420, 450, 512, 1024, 2048):
        rec = attempt(units, W); res['grid'].append(rec); print(json.dumps(rec), flush=True)
    ok = [g['W'] for g in res['grid'] if g['units'] == units and g['ok']]
    bad = [g['W'] for g in res['grid'] if g['units'] == units and not g['ok']]
    if not bad:
        res['max_W'][str(units)] = {'max_ok': max(ok), 'note': 'all grid values accepted (2048 = input dim, upper bound)'}
        continue
    lo, hi = max([w for w in ok if w < min(bad)] or [0]), min(bad)
    while hi - lo > 1:
        mid = (lo + hi) // 2; rec = attempt(units, mid); res['grid'].append(rec); print(json.dumps(rec), flush=True)
        lo, hi = (mid, hi) if rec['ok'] else (lo, mid)
    res['max_W'][str(units)] = {'max_ok': lo, 'min_fail': hi}
res['pass_F1'] = bool(all(g['ok'] for g in res['grid'] if g['W'] in (420, 450)))
tmp = OUT + '.tmp'; json.dump(res, open(tmp, 'w'), indent=1); os.replace(tmp, OUT)
print('[F1]', json.dumps(res['max_W']), 'pass', res['pass_F1'], flush=True)
