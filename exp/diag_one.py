"""Tek konfigurasyon teshisi — ayri surecte calisir (yigin tek surecte cok model kaldiramiyor)."""
import os, sys, json, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3"); os.environ.setdefault("OMP_NUM_THREADS","8")
import numpy as np
from tensorflow import keras
from cnn2snn import quantize, quantize_layer, set_akida_version, AkidaVersion

ap=argparse.ArgumentParser()
ap.add_argument('run_dir'); ap.add_argument('--w',type=int,default=4); ap.add_argument('--a',type=int,default=4)
ap.add_argument('--inw',type=int,default=8); ap.add_argument('--sg',type=int,default=0,help='0=degistirme')
ap.add_argument('--ft',type=int,default=0); ap.add_argument('--tag',default='')
A=ap.parse_args(); D=A.run_dir; SG='spikegen_relu'
d=np.load(f'{D}/arrays.npz'); Xte,yte=d['Xte'],d['yte']
g=np.load(f'{D}/aug.npz'); Xa,ya=g['Xa'],g['ya']
Xtef=Xte.astype('float32'); Xaf=Xa.astype('float32')

m=keras.models.load_model(f'{D}/model_float.h5')
with set_akida_version(AkidaVersion.v1):
    q=quantize(m,weight_quantization=A.w,activ_quantization=A.a,input_weight_quantization=A.inw)
    if A.sg: q=quantize_layer(q,SG,A.sg)
    q.compile(keras.optimizers.Adam(5e-5),keras.losses.SparseCategoricalCrossentropy(from_logits=True),['accuracy'])
    pre=float(q.evaluate(Xtef,yte,verbose=0)[1])
    post=None
    if A.ft:
        q.fit(Xaf,ya,batch_size=32,epochs=A.ft,verbose=0)
        post=float(q.evaluate(Xtef,yte,verbose=0)[1])
sub=keras.Model(q.input,q.get_layer(SG).output)
occ=float((sub.predict(Xtef,verbose=0)>0).mean())
r={'tag':A.tag or f"w{A.w}a{A.a}in{A.inw}"+(f"sg{A.sg}" if A.sg else "")+(f"+{A.ft}ep" if A.ft else ""),
   'w':A.w,'a':A.a,'inw':A.inw,'sg':A.sg,'ft':A.ft,'acc_pre':pre,'acc_post':post,'occupancy':occ}
print("SONUC " + json.dumps(r), flush=True)
