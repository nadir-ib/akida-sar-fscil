import numpy as np, json
import akida
from akida import InputData, FullyConnected, AkidaUnsupervised
R='/home/umut/DEV/Radar-Classification/runs_v7'
f=0; z=np.load(f'{R}/EOC_f{f}/feat/f_clite.npz'); Ftr,ytr,Fnp,Fa,Fte,y=z['Ftr'],z['ytr'],z['Fnp'],z['Fnp_aug'],z['Fte'],z['yte']
W=json.load(open(f'{R}/EOC_f{f}/feat/f_clite.json'))['W_vendor']; DIM=Ftr.shape[1]
runs={(r['rep'],r['K'],r['mode']):r for r in json.load(open(f'{R}/EOC_f{f}/arms/F_sw.json'))['runs']}
zh=np.load(f'{R}/EOC_f{f}/host/host_aug_scores.npz')
def topw(m,W):
    B=np.zeros(len(m),np.uint8); B[np.argsort(-m,kind='stable')[:W]]=1; return B
def protos(rep):
    mu={c:Ftr[ytr==c].astype(np.float64).mean(0) for c in range(35)}
    for c,idx in runs[(rep,5,'step')]['shots'].items():
        idx=np.array(idx); mu[int(c)]=np.concatenate([Fnp[idx].astype(np.float64),Fa[idx].reshape(-1,DIM).astype(np.float64)]).mean(0)
    return np.stack([topw(mu[c],W) for c in range(40)],1)
def model(U,learn):
    m=akida.Model(); m.add(InputData(input_shape=(1,1,DIM),input_bits=1)); m.add(FullyConnected(units=U,activation=False))
    if learn: m.compile(optimizer=AkidaUnsupervised(num_weights=W,num_classes=40,learning_competition=0.1))
    return m
def fwd(m,U):
    X=Fte.reshape(-1,1,1,DIM).astype(np.uint8)
    return np.concatenate([np.asarray(m.forward(X[i:i+4000])).reshape(-1,U) for i in range(0,len(X),4000)])
for rep in (0,13):
    B=protos(rep); Ss=zh[f'binproto__r{rep}_K5_acq'].astype(np.float32)
    for npc,learn in ((1,True),(10,True),(1,False)):
        Bu=np.repeat(B,npc,1); U=Bu.shape[1]; m=model(U,learn)
        m.layers[-1].set_variable('weights',Bu.reshape(1,1,DIM,U).astype(np.int8))
        P=fwd(m,U).reshape(len(Fte),40,npc).max(2).astype(np.float32)
        print('rep',rep,'npc',npc,'learn',learn,'class-score diffs vs saved binproto',int((P!=Ss).sum()))
# R-17 injection: flip one bit in class 37 prototype (W+1 ones) and one swap (W ones but wrong column)
B=protos(0); Ss=zh['binproto__r0_K5_acq'].astype(np.float32)
B2=B.copy(); j=np.where(B2[:,37]==0)[0][0]; B2[j,37]=1
for learn in (True,False):
    m=model(40,learn)
    try:
        m.layers[-1].set_variable('weights',B2.reshape(1,1,DIM,40).astype(np.int8)); P=fwd(m,40).astype(np.float32)
        print('INJECT W+1 ones learn',learn,': accepted; diffs vs saved',int((P!=Ss).sum()))
    except Exception as e: print('INJECT W+1 ones learn',learn,': rejected',repr(e)[:150])
B3=B.copy(); i=np.where(B3[:,37]==1)[0][0]; B3[i,37]=0; B3[j,37]=1
m=model(40,True); m.layers[-1].set_variable('weights',B3.reshape(1,1,DIM,40).astype(np.int8)); P=fwd(m,40).astype(np.float32)
print('INJECT swapped bit (W ones): diffs vs saved',int((P!=Ss).sum()))
