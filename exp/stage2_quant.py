"""Asama 2: 4-bit quantizasyon + ince ayar. Float modeli diskten yukler (ayri surec: kararlilik).
W5: tohumlanmis. B1: model secimi VAL uzerinde."""
import os, sys, argparse
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
os.environ.setdefault("OMP_NUM_THREADS","8"); os.environ.setdefault("TF_NUM_INTRAOP_THREADS","8")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tensorflow import keras
from cnn2snn import quantize, quantize_layer, set_akida_version, AkidaVersion
from tracker import Tracker

ap=argparse.ArgumentParser(); ap.add_argument('run_dir'); A=ap.parse_args()
tk=Tracker.resume(A.run_dir); C=tk.m['config']; SG=C['spikegen_layer']
assert tk.m.get('stage1_complete'), "asama 1 tamamlanmamis"          # W4
np.random.seed(C['seed']); keras.utils.set_random_seed(C['seed'])    # W5

d=np.load(f'{A.run_dir}/arrays.npz')
Xva,yva,Xte,yte,Xun = d['Xva'],d['yva'],d['Xte'],d['yte'],d['Xun']
g=np.load(f'{A.run_dir}/aug.npz'); Xa,ya=g['Xa'],g['ya']
Xaf,Xvaf,Xtef = Xa.astype('float32'),Xva.astype('float32'),Xte.astype('float32')
m=keras.models.load_model(f'{A.run_dir}/model_float.h5')
print(f"float model yuklendi: val={m.evaluate(Xvaf,yva,verbose=0)[1]*100:.1f}%",flush=True)

cb=[keras.callbacks.EarlyStopping('val_accuracy',patience=12,restore_best_weights=True)]
with set_akida_version(AkidaVersion.v1):
    q=quantize(m,weight_quantization=C['weight_bits'],activ_quantization=C['activ_bits'],
               input_weight_quantization=C['input_weight_bits'])
    q=quantize_layer(q,SG,C['spikegen_bits'])
    q.compile(keras.optimizers.Adam(5e-5),keras.losses.SparseCategoricalCrossentropy(from_logits=True),['accuracy'])
    # epochs_quant == 0 -> ince ayar ATLANIR (A6'yi val dilimi uzerinde olcmek icin).
    # Pozitif degerlerde davranis DEGISMEZ, onaylayici kosular etkilenmez.
    if C['epochs_quant'] > 0:
        hq=q.fit(Xaf,ya,batch_size=32,validation_data=(Xvaf,yva),epochs=C['epochs_quant'],verbose=2,callbacks=cb)
        tk.log_history('quant',hq)
    else:
        tk.note('ince ayar ATLANDI (epochs_quant=0)')
    tk.m['closed_set']['quant_val'] ={'accuracy':float(q.evaluate(Xvaf,yva,verbose=0)[1])}
    tk.m['closed_set']['quant_test']={'accuracy':float(q.evaluate(Xtef,yte,verbose=0)[1])}
    q.save(f'{A.run_dir}/model_quant.h5')
print(f"4-bit  val={tk.m['closed_set']['quant_val']['accuracy']*100:.1f}%  "
      f"test={tk.m['closed_set']['quant_test']['accuracy']*100:.1f}%",flush=True)

# Temel cizgi logitleri burada hesaplanir (asama 3'te TF cikarimi yapilmasin)
Lte=np.asarray(q.predict(Xtef,verbose=0)).reshape(len(Xte),-1)
Lun=np.asarray(q.predict(Xun.astype('float32'),verbose=0)).reshape(len(Xun),-1)
np.savez_compressed(f'{A.run_dir}/logits.npz',Lte=Lte,Lun=Lun)
tk.note(f"logitler kaydedildi {Lte.shape} / {Lun.shape}")
tk.save(stage='stage2')
