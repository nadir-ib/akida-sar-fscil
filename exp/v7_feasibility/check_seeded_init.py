"""V7 fizibilite: numpy tohumlu baslangic agirligi (noron basina tam W adet 1) set_variable ile verilip cipe eslenince
ogrenme calisiyor ve tekrarlanabilir mi? Sentetik veri. Kullanim: check_seeded_init.py OUT.json"""
import sys, json, numpy as np, akida
from akida import InputData, FullyConnected, AkidaUnsupervised
DIM, NC, NPC, LC = 2048, 40, 2, 0.1
r = np.random.default_rng(20261006); proto = (r.random((NC, DIM)) < 0.1).astype(np.uint8)
X = np.concatenate([np.where(r.random((10, DIM)) < 0.2, 0, np.repeat(proto[c][None], 10, 0)) for c in range(NC)]).astype(np.uint8)
y = np.repeat(np.arange(NC), 10).astype(np.int32); p = r.permutation(len(X)); X, y = X[p], y[p]
W = int(np.floor(1.2 * np.median(X.sum(1)))); X4 = X.reshape(len(X), 1, 1, DIM)
def seeded_init(seed):
    g = np.random.default_rng(seed); w = np.zeros((DIM, NC * NPC), np.int8)
    for u in range(NC * NPC): w[g.choice(DIM, W, replace=False), u] = 1
    return w.reshape(1, 1, DIM, NC * NPC)
def run(seed):
    m = akida.Model(); m.add(InputData(input_shape=(1, 1, DIM), input_bits=1)); m.add(FullyConnected(units=NC * NPC, activation=False))
    m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC))
    w0 = seeded_init(seed); m.layers[-1].set_variable('weights', w0); m.map(akida.devices()[0], hw_only=True)
    ok = bool((np.array(m.layers[-1].get_variable('weights')) == w0).all()); m.fit(X4, y)
    return ok, np.array(m.layers[-1].get_variable('weights')), m.forward(X4)
a, b, c = run(1), run(1), run(2)
res = {'W': W, 'init_preserved_after_map': [a[0], b[0], c[0]], 'same_seed_weights_identical': bool((a[1] == b[1]).all()),
       'same_seed_potentials_identical': bool((a[2] == b[2]).all()), 'diff_seed_weights_identical': bool((a[1] == c[1]).all()),
       'neurons_changed_by_fit': int((a[1] != seeded_init(1)).any(axis=(0, 1, 2)).sum()), 'n_neurons': NC * NPC}
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res))
