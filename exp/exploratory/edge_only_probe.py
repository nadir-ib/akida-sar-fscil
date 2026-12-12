"""KESIFSEL (F2.1 / F0.3): Akida 1.0'da InputData(1-bit) + FullyConnected edge-only modeli
cipte egitilebiliyor mu? Rastgele ikili veri; dogruluk iddiasi yok."""
import os, time, numpy as np, akida
from akida import InputData, FullyConnected, AkidaUnsupervised
D, NC, NPC, W = 512, 10, 5, 30
rng = np.random.default_rng(0)
proto = (rng.random((NC, D)) < 0.15)
y = rng.integers(0, NC, 400)
X = (proto[y] ^ (rng.random((400, D)) < 0.03)).astype(np.uint8).reshape(400, 1, 1, D)
m = akida.Model()
m.add(InputData(input_shape=(1, 1, D), input_bits=1, name='in'))
m.add(FullyConnected(units=NC * NPC, activation=False, name='edge'))
m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=0.1))
print('ip_version', m.ip_version)
dev = akida.devices()[0]
m.map(dev, hw_only=True)
print('sequences', len(m.sequences), 'passes', [len(s.passes) for s in m.sequences])
t0 = time.perf_counter(); m.fit(X[:300], y[:300].astype(np.int32)); print('fit_s', round(time.perf_counter() - t0, 3))
P = m.forward(X[300:]).reshape(100, NC, NPC).max(2)
print('acc', float((P.argmax(1) == y[300:]).mean()))
