"""Teshis: quantizasyonun hangi adiminda dogruluk kayboluyor?
Sadece TF — akida/convert yok (kararlilik icin)."""
import os, sys, json, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3"); os.environ.setdefault("OMP_NUM_THREADS","8")
import numpy as np
from tensorflow import keras
from cnn2snn import quantize, quantize_layer, set_akida_version, AkidaVersion

ap=argparse.ArgumentParser(); ap.add_argument('run_dir')
ap.add_argument('--ft-epochs', type=int, default=0, help='her adimda ince ayar epoch sayisi')
A=ap.parse_args()
D=A.run_dir
SG='spikegen_relu'
d=np.load(f'{D}/arrays.npz'); Xte,yte=d['Xte'],d['yte']
g=np.load(f'{D}/aug.npz'); Xa,ya=g['Xa'],g['ya']
Xtef=Xte.astype('float32'); Xaf=Xa.astype('float32')

def occupancy(model):
    """spikegen ciktisinin ikili doluluk orani (aktivasyon seyrekligi icin)."""
    try:
        sub=keras.Model(model.input, model.get_layer(SG).output)
        o=sub.predict(Xtef, verbose=0)
        return float((o>0).mean())
    except Exception as e:
        return None

base=keras.models.load_model(f'{D}/model_float.h5')
acc=lambda m: float(m.evaluate(Xtef,yte,verbose=0)[1])
print(f"{'konfigurasyon':42s} {'dogruluk':>9s} {'spikegen doluluk':>17s}")
print("-"*72)
a0=acc(base); print(f"{'float32 (temel)':42s} {a0*100:8.1f}% {occupancy(base) or float('nan'):17.4f}")

configs=[
    ("w8 a8 in8", dict(weight_quantization=8, activ_quantization=8, input_weight_quantization=8), None),
    ("w4 a8 in8", dict(weight_quantization=4, activ_quantization=8, input_weight_quantization=8), None),
    ("w8 a4 in8", dict(weight_quantization=8, activ_quantization=4, input_weight_quantization=8), None),
    ("w4 a4 in8", dict(weight_quantization=4, activ_quantization=4, input_weight_quantization=8), None),
    ("w4 a4 in8 + spikegen 1-bit", dict(weight_quantization=4, activ_quantization=4, input_weight_quantization=8), 1),
    ("w4 a4 in8 + spikegen 2-bit", dict(weight_quantization=4, activ_quantization=4, input_weight_quantization=8), 2),
    ("w4 a4 in8 + spikegen 4-bit", dict(weight_quantization=4, activ_quantization=4, input_weight_quantization=8), 4),
]
res={'float': {'acc': a0, 'occupancy': occupancy(base)}}
for name,kw,sg in configs:
    m=keras.models.load_model(f'{D}/model_float.h5')
    with set_akida_version(AkidaVersion.v1):
        q=quantize(m, **kw)
        if sg is not None: q=quantize_layer(q, SG, sg)
        q.compile(keras.optimizers.Adam(5e-5),
                  keras.losses.SparseCategoricalCrossentropy(from_logits=True),['accuracy'])
        a_pre=acc(q); occ=occupancy(q)
        a_post=None
        if A.ft_epochs>0:
            q.fit(Xaf,ya,batch_size=32,epochs=A.ft_epochs,verbose=0)
            a_post=acc(q); occ=occupancy(q)
    tag=f"{name}" + (f" +{A.ft_epochs}ep" if A.ft_epochs else "")
    show=a_post if a_post is not None else a_pre
    print(f"{tag:42s} {show*100:8.1f}% {occ if occ is not None else float('nan'):17.4f}"
          + (f"   (ince ayar oncesi {a_pre*100:.1f}%)" if a_post is not None else ""))
    res[name]={'acc_pre_ft':a_pre,'acc_post_ft':a_post,'occupancy':occ}
json.dump(res, open(f'{D}/diag_quant{"_ft" if A.ft_epochs else ""}.json','w'), indent=1)
