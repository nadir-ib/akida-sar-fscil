import os,sys,json
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
import numpy as np
from tensorflow import keras
from cnn2snn import load_quantized_model, set_akida_version, AkidaVersion
rd=sys.argv[1]
d=np.load(rd+'/arrays.npz'); Xtr=d['Xtr'].astype('float32'); ytr=d['ytr']
with set_akida_version(AkidaVersion.v1):
    q=load_quantized_model(rd+'/model_quant.h5')
names=[l.name for l in q.layers]
i=names.index('spikegen_relu')
pre=keras.Model(q.input, q.layers[i-1].output)
Z=pre.predict(Xtr,verbose=0,batch_size=32).reshape(len(Xtr),-1)
nc=int(ytr.max()+1)
row={'run':os.path.basename(rd),'dim':int(Z.shape[1])}
for v in (1.0,2.0,3.75,6.0):
    bits=(Z> v/2.0).sum(1)
    row[f'{v}']={'mean_bits':float(bits.mean()),'ratio':float(bits.mean()/Z.shape[1]),
        'cv':float(bits.std()/max(bits.mean(),1e-9)),
        'cmin':float(min(bits[ytr==c].mean() for c in range(nc))),
        'cmax':float(max(bits[ytr==c].mean() for c in range(nc))),
        'frac_below_W30':float((bits<30).mean())}
print("JSON "+json.dumps(row))
