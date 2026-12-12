"""P1b — tam tavan taramasi, DUYARLILIK ANALIZI.

POST-HOC. On-kayitli iddiayi (P1, %17 kurali) DEGISTIRMEZ, savunur.
Amac: "neden %17 hedefi? isine gelen referans sayiyi sectiniz" itirazina olculmus cevap.
Sorulan soru: kazanc hedef seciminin artefakti mi, yoksa 3.75'ten uzaklasmanin kendisi mi?
"""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida
from akida import FullyConnected, AkidaUnsupervised

GRID=[0.5,1.0,1.5,2.0,2.5,3.0,3.75]; N_TIE=20
ap=argparse.ArgumentParser(); ap.add_argument('run_dir')
ap.add_argument('--repeats',type=int,default=5); ap.add_argument('--out',required=True)
ap.add_argument('--ceil',type=float,default=None); A=ap.parse_args()
C=json.load(open(A.run_dir+'/manifest.json'))['config']
KN,NPC,W,SEED,LC=C['known'],C['npc'],C['num_weights'],C['seed'],C['learning_competition']; NC=len(KN)
d=np.load(A.run_dir+'/arrays.npz')
Xtr,ytr,Xva,yva,Xte,yte=d['Xtr'],d['ytr'],d['Xva'],d['yva'],d['Xte'],d['yte']
dev=akida.devices()[0]
out={'run':os.path.basename(A.run_dir),'status':'POST-HOC DUYARLILIK ANALIZI',
     'note':'on-kayitli P1 iddiasini degistirmez','grid':GRID,'n_repeats':A.repeats,'cells':{}}
def sc(P,y,rng):
    ismax=(P==P.max(1,keepdims=True))
    return (float((P.argmax(1)==y).mean()),
            float(np.mean([float(((rng.random(P.shape)*ismax).argmax(1)==y).mean()) for _ in range(N_TIE)])),
            float((ismax.sum(1)>1).mean()))
for ceil in ([A.ceil] if A.ceil else GRID):
    with set_akida_version(AkidaVersion.v1):
        q=load_quantized_model(A.run_dir+'/model_quant.h5')
        L=[l for l in q.layers if l.name=='spikegen_relu'][0]
        L.max_value_=tf.constant(ceil,dtype=tf.float32); L.step_=tf.constant(ceil/float(L.levels),dtype=tf.float32)
        ak=convert(q)
    ak.map(dev,hw_only=True); ak.pop_layer(); ak.map(dev,hw_only=True)
    F=ak.forward(Xtr).reshape(len(Xtr),-1); bits=(F>0).sum(1)
    pc=[float(bits[ytr==c].mean()) for c in range(NC)]
    rng=np.random.default_rng(SEED+2000); tv=[];tt=[];tf_=[]
    for r in range(A.repeats):
        if len(ak.layers) and ak.layers[-1].name=='edge': ak.pop_layer()
        ak.add(FullyConnected(name='edge',units=NC*NPC,activation=False))
        ak.compile(optimizer=AkidaUnsupervised(num_weights=W,num_classes=NC,learning_competition=LC))
        ak.map(dev,hw_only=True)
        pm=np.random.default_rng(SEED+7+r).permutation(len(Xtr)); ak.fit(Xtr[pm],ytr[pm].astype(np.int32))
        B=lambda X: ak.forward(X).reshape(len(X),NC,NPC).max(2)
        _,v,_=sc(B(Xva),yva,rng); a,t,tfr=sc(B(Xte),yte,rng)
        tv.append(v); tt.append(t); tf_.append(tfr)
    out['cells'][str(ceil)]={'ceil':ceil,'occupancy':float(bits.mean()/F.shape[1]),
      'class_ratio':float(max(pc)/max(1e-9,min(pc))),'cv':float(bits.std()/bits.mean()),
      'val_tie_random':float(np.mean(tv)),'test_tie_random':float(np.mean(tt)),
      'test_std':float(np.std(tt,ddof=1)),'tie_fraction':float(np.mean(tf_))}
    c=out['cells'][str(ceil)]
    print(f"  tavan {ceil:5.2f}  doluluk {c['occupancy']*100:5.2f}%  sinif orani {c['class_ratio']:4.2f}  "
          f"val {c['val_tie_random']:.4f}  TEST {c['test_tie_random']:.4f} +- {c['test_std']:.4f}",flush=True)
    del ak
json.dump(out,open(A.out,'w'),indent=1); print(f"  yazildi: {A.out}",flush=True)
