"""BLOCK-G: sinif basina aktif bit sayisini OLC ve artefakta yaz.

FROZEN_PROTOCOL K1'in a-priori gerekcesi "egitim bolumunde gorulebilir bir ozellik"
diyor ama uretilen bir olcum kaydi yoktu. Bu betik onu uretir.
Yalniz EGITIM bolumunu okur; test ve bilinmeyen kumelere hic dokunmaz.
"""
import os, sys, json, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

ap=argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--out',required=True)
A=ap.parse_args()
m=json.load(open(f'{A.run_dir}/manifest.json'))
KNOWN=m['config']['known']; SPLIT=m['config']['split_id']
assert m.get('stage2_complete'), "asama 2 tamamlanmamis"

d=np.load(f'{A.run_dir}/arrays.npz')
Xtr,ytr=d['Xtr'],d['ytr']
assert len(Xtr)==m['data']['n_train'], f"egitim sayisi uyusmuyor {len(Xtr)} != {m['data']['n_train']}"

from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
with set_akida_version(AkidaVersion.v1):
    q=load_quantized_model(f'{A.run_dir}/model_quant.h5'); ak=convert(q)
del q
import akida
dev=akida.devices()[0]
ak.pop_layer()                      # siniflandiriciyi at -> spike generator cikisi
ak.map(dev, hw_only=True)
F_raw=ak.forward(Xtr).reshape(len(Xtr),-1)
# ikili kontrolu cast'ten ONCE: uint8'e cast 256'nin katlarini sifira sarip kontrolu kandirabilir
assert set(np.unique(F_raw).tolist()).issubset({0,1}), f"ikili degil: {np.unique(F_raw)[:8]}"
F=F_raw.astype(np.uint8)

bits=F.sum(1)                        # ornek basina birlenmis bit sayisi
per={}
for ci,c in enumerate(KNOWN):
    b=bits[ytr==ci]
    per[c]={'n_samples':int(len(b)),'mean':float(b.mean()),'std':float(b.std(ddof=1)),
            'min':int(b.min()),'max':int(b.max()),'median':float(np.median(b))}
means=np.array([per[c]['mean'] for c in KNOWN])

# K1 gerekcesinin dogrudan kaniti: potansiyel min(W, ||x||_0) ile sinirli.
# Onemli olan bit sayisinin kendisi degil, W'nin gercekten baglayici olup olmadigi.
W=int(m['config']['num_weights'])
eff=np.minimum(bits, W)
for ci,c in enumerate(KNOWN):
    e=eff[ytr==ci]; b=bits[ytr==ci]
    per[c]['effective_ceiling_mean']=float(e.mean())
    per[c]['frac_below_W']=float((b<W).mean())
eff_means=np.array([per[c]['effective_ceiling_mean'] for c in KNOWN])
res={'split_id':SPLIT,'run_dir':A.run_dir,'partition':'train',
     'n_train':int(len(Xtr)),'feature_dim':int(F.shape[1]),
     'known_classes':KNOWN,'per_class':per,
     'class_mean_min':float(means.min()),'class_mean_max':float(means.max()),
     'ratio_max_over_min':float(means.max()/means.min()),
     'overall_mean_bits':float(bits.mean()),
     'overall_occupancy':float(F.mean()),
     'W':W,
     'frac_samples_below_W':float((bits<W).mean()),
     'effective_ceiling_min':float(eff_means.min()),
     'effective_ceiling_max':float(eff_means.max()),
     'effective_ceiling_ratio':float(eff_means.max()/eff_means.min())}
json.dump(res,open(A.out,'w'),indent=1)
print(f"s{SPLIT}: sinif ort {means.min():.1f}-{means.max():.1f} bit, oran "
      f"{res['ratio_max_over_min']:.2f}x | W={W}, ||x||0<W olan ornek {res['frac_samples_below_W']:.3f}, "
      f"fiili tavan orani {res['effective_ceiling_ratio']:.2f}x")
