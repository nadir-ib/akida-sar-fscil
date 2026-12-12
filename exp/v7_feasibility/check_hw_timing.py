"""V7 fizibilite F5 ek: HW fit/forward suresinin birim sayisi (40/100/200/400) ve sorgu sayisiyla olceklenmesi. SENTETIK veri.
Kullanim: check_hw_timing.py OUT.json"""
import sys, os, json, time
import numpy as np
import akida
from akida import InputData, FullyConnected, AkidaUnsupervised
OUT = sys.argv[1]; DIM, NC, W = 2048, 40, 410
r = np.random.default_rng(3)
X = (r.random((16000, DIM)) < 0.17).astype(np.uint8).reshape(-1, 1, 1, DIM); y = (np.arange(16000) % 35).astype(np.int32)
dev = akida.devices()[0]; res = {'W': W, 'rows': []}
for units in (40, 80, 120, 160, 200, 280, 400):
    for hw in (True, False):
        m = akida.Model(); m.add(InputData(input_shape=(1, 1, DIM), input_bits=1)); m.add(FullyConnected(units=units, activation=False))
        m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=0.1))
        if hw: m.map(dev, hw_only=True)
        row = {'units': units, 'backend': 'hw' if hw else 'sw'}
        t0 = time.perf_counter(); m.fit(X[:5600], y[:5600]); row['fit5600_s'] = time.perf_counter() - t0
        for n in (1000, 4000, 16000):
            t0 = time.perf_counter(); m.forward(X[:n]); row[f'fwd{n}_s'] = time.perf_counter() - t0
        if hw:
            m2 = akida.Model(); m2.add(InputData(input_shape=(1, 1, DIM), input_bits=1)); m2.add(FullyConnected(units=units, activation=False))
            m2.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=0.1)); m2.map(dev, hw_only=True)
            t0 = time.perf_counter(); m2.forward(X[:4000]); row['fwd4000_before_any_fit_s'] = time.perf_counter() - t0
            t0 = time.perf_counter(); m2.forward(X[:4000], batch_size=4000) if 'batch_size' in m2.forward.__doc__ else None; row['fwd4000_bs4000_s'] = time.perf_counter() - t0
        res['rows'].append(row); print(json.dumps(row), flush=True)
tmp = OUT + '.tmp'; json.dump(res, open(tmp, 'w'), indent=1); os.replace(tmp, OUT)
