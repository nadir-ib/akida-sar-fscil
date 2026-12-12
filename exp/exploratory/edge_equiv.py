"""KESIFSEL (F0.3 dogrulamasi): mevcut yol (tam model, spikegen cipte, edge ayni dizide) ile
yeni yol (oznitelik diske -> edge-only InputData+FC) ayni veride ayni agirligi ogreniyor mu?
Gelistirme bolmesi s0, tavan 2.5, yalniz taban egitimi."""
import os, sys, json
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, tensorflow as tf, akida
import novel_data as nd
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
from akida import FullyConnected, InputData, AkidaUnsupervised
RUN = 'runs/20260918_000019_A1_s0'; CEIL = 2.5
D = nd.load(RUN); C = D['C']; NPC, W, LC = C['npc'], C['num_weights'], C['learning_competition']; NC = 10
dev = akida.devices()[0]
with set_akida_version(AkidaVersion.v1):
    q = load_quantized_model(RUN + '/model_quant.h5')
    L = [l for l in q.layers if l.name == 'spikegen_relu'][0]
    L.max_value_ = tf.constant(CEIL, dtype=tf.float32); L.step_ = tf.constant(CEIL / float(L.levels), dtype=tf.float32)
    ak = convert(q)
ak.pop_layer(); ak.map(dev, hw_only=True)
pm = np.random.default_rng(7).permutation(len(D['Xtr'])); X, y = D['Xtr'][pm], D['ytr'][pm].astype(np.int32)
Fx = ak.forward(X).reshape(len(X), -1).astype(np.uint8); dim = Fx.shape[1]
Fte = ak.forward(D['Xte']).reshape(len(D['Xte']), -1).astype(np.uint8)
def path_A():
    if ak.layers[-1].name == 'edge': ak.pop_layer()
    ak.add(FullyConnected(name='edge', units=NC * NPC, activation=False))
    ak.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC)); ak.map(dev, hw_only=True)
    ak.fit(X, y); Wt = np.array(ak.layers[-1].get_variable('weights'))
    return Wt, ak.forward(D['Xte']).reshape(len(Fte), NC, NPC).max(2)
def path_B():
    m = akida.Model(); m.add(InputData(input_shape=(1, 1, dim), input_bits=1, name='in'))
    m.add(FullyConnected(units=NC * NPC, activation=False, name='edge'))
    m.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=NC, learning_competition=LC)); m.map(dev, hw_only=True)
    m.fit(Fx.reshape(-1, 1, 1, dim), y); Wt = np.array(m.layers[-1].get_variable('weights'))
    P = m.forward(Fte.reshape(-1, 1, 1, dim)).reshape(len(Fte), NC, NPC).max(2); m.unmap() if hasattr(m, 'unmap') else None
    return Wt, P
res = {'A': [], 'B': []}; Ws = {'A': [], 'B': []}
for i in range(3):
    for k, f in (('A', path_A), ('B', path_B)):
        Wt, P = f(); Ws[k].append(Wt); res[k].append(float((P.argmax(1) == D['yte']).mean()))
diff = lambda a, b: int((a != b).sum())
r = dict(dim=dim, NPC=NPC, units=NC * NPC, acc_A=res['A'], acc_B=res['B'],
         wdiff_within_A=[diff(Ws['A'][0], Ws['A'][j]) for j in (1, 2)],
         wdiff_within_B=[diff(Ws['B'][0], Ws['B'][j]) for j in (1, 2)],
         wdiff_between=[diff(Ws['A'][j], Ws['B'][j]) for j in range(3)],
         n_weights=int(Ws['A'][0].size), nonzero_A=int((Ws['A'][0] != 0).sum()))
print(json.dumps(r))
os.makedirs('docs/paper/evidence/exploratory_v6', exist_ok=True)
json.dump(r, open('docs/paper/evidence/exploratory_v6/edge_equiv_s0.json', 'w'), indent=1)
