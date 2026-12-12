import os,sys,json,time
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
import numpy as np, tensorflow as tf
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
rd=sys.argv[1]; CEIL=float(sys.argv[2]); NREP=int(sys.argv[3]) if len(sys.argv)>3 else 2
tkm=json.load(open(rd+'/manifest.json')); C=tkm['config']
KN=C['known']; NPC=C['npc']; W=int(os.environ.get("WOVR", C["num_weights"])); SEED=C['seed']
d=np.load(rd+'/arrays.npz'); Xtr,ytr,Xva,yva,Xte,yte=d['Xtr'],d['ytr'],d['Xva'],d['yva'],d['Xte'],d['yte']
with set_akida_version(AkidaVersion.v1):
    q=load_quantized_model(rd+'/model_quant.h5')
    L=[l for l in q.layers if l.name=='spikegen_relu'][0]
    old=float(L.max_value_.numpy())
    L.max_value_=tf.constant(CEIL,dtype=tf.float32)
    L.step_=tf.constant(CEIL/float(L.levels),dtype=tf.float32)
    ak=convert(q)
import akida
from akida import FullyConnected, AkidaUnsupervised
dev=akida.devices()[0]; ak.map(dev,hw_only=True)
thr=np.asarray(ak.layers[-2].get_variable('threshold')).ravel()
ak.pop_layer()
F=lambda X: ak.forward(X).reshape(len(X),-1)
Ftr=F(Xtr); bits=(Ftr>0).sum(1)
res={"W":W,"run":os.path.basename(rd),'ceil_old':old,'ceil_new':CEIL,
     'mean_bits':float(bits.mean()),'ratio':float(bits.mean()/Ftr.shape[1]),
     'cv':float(bits.std()/bits.mean()) if bits.mean()>0 else None,
     'class_ratio':float(max(bits[ytr==c].mean() for c in range(len(KN)))/max(1e-9,min(bits[ytr==c].mean() for c in range(len(KN))))),
     'akida_threshold_mean':float(thr.mean())}
accv=[];acct=[]
for r in range(NREP):
    if ak.layers[-1].name=='edge': ak.pop_layer()
    ak.add(FullyConnected(name='edge',units=len(KN)*NPC,activation=False))
    ak.compile(optimizer=AkidaUnsupervised(num_weights=W,num_classes=len(KN),learning_competition=C['learning_competition']))
    ak.map(dev,hw_only=True)
    pm=np.random.default_rng(SEED+7+r).permutation(len(Xtr))
    ak.fit(Xtr[pm],ytr[pm].astype(np.int32))
    B=lambda X: ak.forward(X).reshape(len(X),len(KN),NPC).max(2)
    accv.append(float((B(Xva).argmax(1)==yva).mean()))
    acct.append(float((B(Xte).argmax(1)==yte).mean()))
res['val']=accv; res['val_mean']=float(np.mean(accv))
res['test']=acct; res['test_mean']=float(np.mean(acct))
print("JSON "+json.dumps(res))
