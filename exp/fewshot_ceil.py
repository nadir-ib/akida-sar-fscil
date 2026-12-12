"""P3b — cip ustu az-orneklı egri, C-lite tavaninda.
P3 (host NCM) ile ADIL karsilastirma icin: ayni tavan, ayni bolmeler, ayni atis noktalari,
ayni tekrar sayisi, ayni bag-kirma kurali (V2 P0b)."""
import os, sys, json, time, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
import akida
from akida import FullyConnected, AkidaUnsupervised

SHOTS=[1,2,5,10,20,'all']; N_TIE=20
ap=argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--clite',required=True)
ap.add_argument('--repeats',type=int,default=10); ap.add_argument('--out',required=True); A=ap.parse_args()
C=json.load(open(A.run_dir+'/manifest.json'))['config']
KN,NPC,W,SEED,LC=C['known'],C['npc'],C['num_weights'],C['seed'],C['learning_competition']; NC=len(KN)
CEIL=json.load(open(A.clite))['chosen_ceil']
d=np.load(A.run_dir+'/arrays.npz'); Xtr,ytr,Xte,yte=d['Xtr'],d['ytr'],d['Xte'],d['yte']
dev=akida.devices()[0]
with set_akida_version(AkidaVersion.v1):
    q=load_quantized_model(A.run_dir+'/model_quant.h5')
    L=[l for l in q.layers if l.name=='spikegen_relu'][0]
    L.max_value_=tf.constant(CEIL,dtype=tf.float32); L.step_=tf.constant(CEIL/float(L.levels),dtype=tf.float32)
    ak=convert(q)
ak.map(dev,hw_only=True); ak.pop_layer(); ak.map(dev,hw_only=True)
per={c:np.where(ytr==c)[0] for c in range(NC)}; maxs=min(len(v) for v in per.values())
out={'run':os.path.basename(A.run_dir),'ceil':CEIL,'n_repeats':A.repeats,'cells':{},
     'max_shots_available':int(maxs)}
for k in SHOTS:
    if k!='all' and k>maxs: continue
    acc=[]; fits=[]
    for r in range(A.repeats):
        rng=np.random.default_rng(SEED+7+r)
        idx=(np.arange(len(ytr)) if k=='all' else
             np.concatenate([rng.choice(v,size=k,replace=False) for v in per.values()]))
        if len(ak.layers) and ak.layers[-1].name=='edge': ak.pop_layer()
        ak.add(FullyConnected(name='edge',units=NC*NPC,activation=False))
        ak.compile(optimizer=AkidaUnsupervised(num_weights=W,num_classes=NC,learning_competition=LC))
        ak.map(dev,hw_only=True)
        sub=idx[rng.permutation(len(idx))]
        t0=time.perf_counter(); ak.fit(Xtr[sub],ytr[sub].astype(np.int32)); fits.append(time.perf_counter()-t0)
        P=ak.forward(Xte).reshape(len(Xte),NC,NPC).max(2)
        ismax=(P==P.max(1,keepdims=True))
        acc.append({'argmax':float((P.argmax(1)==yte).mean()),
                    'tie_random':float(np.mean([float(((rng.random(P.shape)*ismax).argmax(1)==yte).mean())
                                                for _ in range(N_TIE)])),
                    'tie_fraction':float((ismax.sum(1)>1).mean())})
    out['cells'][str(k)]={'shots':str(k),'n_train':int(len(idx)),
        'argmax_mean':float(np.mean([a['argmax'] for a in acc])),
        'tie_random_mean':float(np.mean([a['tie_random'] for a in acc])),
        'tie_random_std':float(np.std([a['tie_random'] for a in acc],ddof=1)),
        'tie_fraction_mean':float(np.mean([a['tie_fraction'] for a in acc])),
        'fit_ms_mean':float(np.mean(fits)*1000),'n_repeats':len(acc)}
    print(f"  {str(k):>3s}-atis: {out['cells'][str(k)]['tie_random_mean']:.4f}  "
          f"({out['cells'][str(k)]['fit_ms_mean']:.0f} ms)",flush=True)
json.dump(out,open(A.out,'w'),indent=1); print(f"  yazildi: {A.out}",flush=True)
