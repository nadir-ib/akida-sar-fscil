"""Az ornekli ogrenme egrisi: cip ustu prototip katmani sinif basina KAC ornekle ne kadar ogreniyor?

Bu, projenin hic yapmadigi deney. Kapali kume dogrulugu zaten 0.8738 (sinif basina ~65 ornek).
Soru: 1, 2, 5, 10, 20, 40 ornekle ne oluyor?

Secim yapilmiyor, egri olculuyor. Hem val hem test raporlaniyor.
"""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

ap=argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--out',required=True)
ap.add_argument('--shots', type=int, nargs='+', default=[1,2,5,10,20,40])
ap.add_argument('--repeats', type=int, default=5)
A=ap.parse_args()

m=json.load(open(f'{A.run_dir}/manifest.json')); C=m['config']
assert m.get('stage2_complete')
KNOWN=C['known']; NPC=C['npc']; W=C['num_weights']; LC=C['learning_competition']; SEED=C['seed']
d=np.load(f'{A.run_dir}/arrays.npz')
Xtr,ytr,Xva,yva,Xte,yte = d['Xtr'],d['ytr'],d['Xva'],d['yva'],d['Xte'],d['yte']
del d

from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
with set_akida_version(AkidaVersion.v1):
    q=load_quantized_model(f'{A.run_dir}/model_quant.h5'); ak=convert(q)
del q
import akida
from akida import AkidaUnsupervised, FullyConnected
dev=akida.devices()[0]
ak.pop_layer(); ak.map(dev, hw_only=True)

def fit_and_eval(idx, r):
    if len(ak.layers) and ak.layers[-1].name=='edge': ak.pop_layer()
    ak.add(FullyConnected(name='edge', units=len(KNOWN)*NPC, activation=False))
    ak.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=len(KNOWN),
                                           learning_competition=LC))
    ak.map(dev, hw_only=True)
    pm=np.random.default_rng(SEED+7+r).permutation(len(idx))
    sub=idx[pm]
    t0=time.perf_counter(); ak.fit(Xtr[sub], ytr[sub].astype(np.int32)); fs=time.perf_counter()-t0
    blocks=lambda X: ak.forward(X).reshape(len(X), len(KNOWN), NPC).max(2)
    return (float((blocks(Xva).argmax(1)==yva).mean()),
            float((blocks(Xte).argmax(1)==yte).mean()), fs, len(sub))

res=[]
per_cls={c: np.where(ytr==c)[0] for c in range(len(KNOWN))}
maxshot=min(len(v) for v in per_cls.values())
for k in A.shots + ['all']:
    va,te,fs,ns=[],[],[],[]
    for r in range(A.repeats):
        rng=np.random.default_rng(1000+r)
        if k=='all': idx=np.arange(len(Xtr))
        else:
            if k>maxshot: continue
            idx=np.concatenate([rng.choice(v, size=k, replace=False) for v in per_cls.values()])
        a,b,f,n=fit_and_eval(idx,r); va.append(a); te.append(b); fs.append(f); ns.append(n)
    if not va: continue
    row={'shots':k,'n_train':int(np.mean(ns)),
         'val_mean':float(np.mean(va)),'val_std':float(np.std(va,ddof=1)) if len(va)>1 else 0.0,
         'test_mean':float(np.mean(te)),'test_std':float(np.std(te,ddof=1)) if len(te)>1 else 0.0,
         'fit_s_mean':float(np.mean(fs)),'repeats':len(va)}
    res.append(row)
    print(f"  {str(k):>4} ornek/sinif (n={row['n_train']:4d})  val {row['val_mean']:.4f}+-{row['val_std']:.4f}  "
          f"test {row['test_mean']:.4f}+-{row['test_std']:.4f}  fit {row['fit_s_mean']:.2f}s", flush=True)
json.dump({'run_dir':A.run_dir,'split_id':C['split_id'],'known':KNOWN,'npc':NPC,'W':W,
           'max_shots_available':int(maxshot),'curve':res,
           'note':'Secim yapilmadi; egri olculdu. Val ve test birlikte raporlaniyor.'},
          open(A.out,'w'), indent=1)
print(f"yazildi: {A.out}")
