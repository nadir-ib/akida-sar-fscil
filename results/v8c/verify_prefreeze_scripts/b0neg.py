import os, sys, json, numpy as np
os.environ['TF_USE_LEGACY_KERAS']='1'; os.environ['CUDA_VISIBLE_DEVICES']='-1'; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_data as vd
from cnn2snn import convert, set_akida_version, AkidaVersion
fd='/home/umut/DEV/Radar-Classification/runs_v7/EOC_f0'
d=np.load(f'{fd}/arrays.npz'); Z=np.load(f'{fd}/feat/f_clite.npz')
X=d['Xtr'][:100]; Fref=Z['Ftr'][:100]
for ceil in (0.5, 0.75):
    q,L,c=vd.load_trunk(f'{fd}/B1ft', ceil)
    with set_akida_version(AkidaVersion.v1): ak=convert(q)
    Fs=np.concatenate([ak.forward(vd.prep_uint8(X[i:i+50])) for i in range(0,100,50)]).reshape(100,-1).astype(np.uint8)
    print('ceil',ceil,'rows differing',int((Fs!=Fref).any(1).sum()),'of 100; bits',int((Fs!=Fref).sum()))
