import os,sys,json,itertools,time
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
import numpy as np
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
rd=sys.argv[1]; BASE=[int(x) for x in sys.argv[2].split(',')]
C=json.load(open(rd+'/manifest.json'))['config']
KN=C['known']; NPC=C['npc']; W=C['num_weights']; SEED=C['seed']; NC=len(KN)
NEW=[c for c in range(NC) if c not in BASE]
d=np.load(rd+'/arrays.npz'); Xtr,ytr,Xte,yte=d['Xtr'],d['ytr'],d['Xte'],d['yte']
with set_akida_version(AkidaVersion.v1):
    q=load_quantized_model(rd+'/model_quant.h5'); ak=convert(q)
import akida
from akida import FullyConnected, AkidaUnsupervised
dev=akida.devices()[0]
ak.pop_layer(); ak.map(dev,hw_only=True)
ak.add(FullyConnected(name='edge',units=NC*NPC,activation=False))
ak.compile(optimizer=AkidaUnsupervised(num_weights=W,num_classes=NC,learning_competition=C['learning_competition']))
ak.map(dev,hw_only=True)
def B(X): return ak.forward(X).reshape(len(X),NC,NPC).max(2)
def acc(classes, restrict):
    msk=np.isin(yte,classes); P=B(Xte[msk])
    if restrict is not None:
        sel=np.array(restrict); pred=sel[P[:,sel].argmax(1)]
    else: pred=P.argmax(1)
    return float((pred==yte[msk]).mean()), int(msk.sum())
rng=np.random.default_rng(SEED+7)
# --- phase 1: base only
m1=np.isin(ytr,BASE); i1=np.where(m1)[0]; i1=i1[rng.permutation(len(i1))]
ak.fit(Xtr[i1],ytr[i1].astype(np.int32))
Wv1=np.array(ak.layers[-1].get_variable('weights'))
Tv1=np.array(ak.layers[-1].get_variable('threshold_learning'))
base_before_restricted,nb=acc(BASE,BASE)
base_before_full,_=acc(BASE,None)
# --- phase 2: new classes only, SAME layer, no recompile
m2=np.isin(ytr,NEW); i2=np.where(m2)[0]; i2=i2[rng.permutation(len(i2))]
ak.fit(Xtr[i2],ytr[i2].astype(np.int32))
Wv2=np.array(ak.layers[-1].get_variable('weights'))
Tv2=np.array(ak.layers[-1].get_variable('threshold_learning'))
base_after_restricted,_=acc(BASE,BASE)
base_after_full,_=acc(BASE,None)
new_full,nn=acc(NEW,None)
all_full,na=acc(list(range(NC)),None)
# weight-level: which neurons changed?
Wv1r=Wv1.reshape(-1,NC*NPC) if Wv1.ndim>2 else Wv1
chg=(Wv1!=Wv2)
per_neuron_changed=[int(chg[...,u].sum()) for u in range(NC*NPC)]
base_units=[u for u in range(NC*NPC) if (u//NPC) in BASE]
new_units=[u for u in range(NC*NPC) if (u//NPC) in NEW]
out={'run':os.path.basename(rd),'base':BASE,'new':NEW,'n_base_test':nb,'n_new_test':nn,
 'base_before_restricted':base_before_restricted,'base_after_restricted':base_after_restricted,
 'base_before_full5':base_before_full,'base_after_full5':base_after_full,
 'new_full5':new_full,'all_full5':all_full,
 'base_weight_changes':int(sum(per_neuron_changed[u] for u in base_units)),
 'new_weight_changes':int(sum(per_neuron_changed[u] for u in new_units)),
 'base_thr_delta':float(np.abs(Tv1.ravel()[base_units]-Tv2.ravel()[base_units]).sum()),
 'fit1_n':int(len(i1)),'fit2_n':int(len(i2))}
print("JSON "+json.dumps(out))
