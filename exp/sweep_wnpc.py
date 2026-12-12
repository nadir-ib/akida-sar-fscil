"""§4.2 borcu: W ve NPC'nin nasil secildigini OLCUME bagla.

FROZEN_PROTOCOL K2 "yalniz kapali-kume VAL dogrulugu ile secilir" diyor ama kayitli bir
tarama YOK: kosularda yalnizca iki (NPC, W) kombinasyonu var ve biri protokol oncesi.
Bu betik taramayi KESIF bolmelerinde ve YALNIZ dogrulama dilimi uzerinde kosar.

Acik-kume metrigi HIC hesaplanmaz; bilinmeyen sinif hic okunmaz. Secim kirletilemez.
"""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

ap=argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--out', required=True)
ap.add_argument('--npc', type=int, nargs='+', default=[5,10,20])
ap.add_argument('--weights', type=int, nargs='+', default=[15,30,60])
ap.add_argument('--repeats', type=int, default=3)
A=ap.parse_args()

m=json.load(open(f'{A.run_dir}/manifest.json')); C=m['config']
assert m.get('stage2_complete'), "asama 2 tamamlanmamis"
KNOWN=C['known']; SEED=C['seed']; LC=C['learning_competition']
d=np.load(f'{A.run_dir}/arrays.npz')
Xtr,ytr,Xva,yva = d['Xtr'],d['ytr'],d['Xva'],d['yva']
assert 'Xun' in d, "beklenen anahtar yok"           # okunmayacak, varligi teyit icin
del d

from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
with set_akida_version(AkidaVersion.v1):
    q=load_quantized_model(f'{A.run_dir}/model_quant.h5'); ak=convert(q)
del q
import akida
from akida import AkidaUnsupervised, FullyConnected
dev=akida.devices()[0]
ak.pop_layer(); ak.map(dev, hw_only=True)

def run(npc, W, r):
    if len(ak.layers) and ak.layers[-1].name=='edge': ak.pop_layer()
    ak.add(FullyConnected(name='edge', units=len(KNOWN)*npc, activation=False))
    ak.compile(optimizer=AkidaUnsupervised(num_weights=W, num_classes=len(KNOWN),
                                           learning_competition=LC))
    ak.map(dev, hw_only=True)
    pm=np.random.default_rng(SEED+7+r).permutation(len(Xtr))
    t0=time.perf_counter(); ak.fit(Xtr[pm], ytr[pm].astype(np.int32)); fit_s=time.perf_counter()-t0
    top=ak.forward(Xva).reshape(len(Xva), len(KNOWN), npc).max(2)
    return float((top.argmax(1)==yva).mean()), fit_s

res=[]
for npc in A.npc:
    for W in A.weights:
        accs=[]; ts=[]
        for r in range(A.repeats):
            a,t=run(npc,W,r); accs.append(a); ts.append(t)
        res.append({'npc':npc,'num_weights':W,'val_accuracy_mean':float(np.mean(accs)),
                    'val_accuracy_std':float(np.std(accs,ddof=1)) if len(accs)>1 else 0.0,
                    'values':accs,'n_repeats':len(accs),'fit_s_mean':float(np.mean(ts))})
        print(f"  NPC={npc:3d} W={W:3d}  val acc {np.mean(accs):.4f} +- "
              f"{np.std(accs,ddof=1) if len(accs)>1 else 0:.4f}", flush=True)
json.dump({'run_dir':A.run_dir,'split_id':C['split_id'],'known':KNOWN,
           'selection_quantity':'closed-set accuracy on the azimuth-disjoint validation slice',
           'unknown_classes_read':False,'n_val':int(len(Xva)),
           'learning_competition':LC,'grid':res}, open(A.out,'w'), indent=1)
print(f"yazildi: {A.out}")
