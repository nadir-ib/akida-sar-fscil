"""Asama 3: cip + temel cizgiler + acik kume. W5: tohumlanmis. W9: cip ustu ogrenme icin karistirilmis."""
import os, sys, argparse, time
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
os.environ.setdefault("OMP_NUM_THREADS","8"); os.environ.setdefault("TF_NUM_INTRAOP_THREADS","8")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tracker import Tracker
from sklearn.metrics import roc_auc_score
def _auroc(k, u):
    return float(roc_auc_score(np.r_[np.ones(len(k)), np.zeros(len(u))], np.r_[k, u]))

ap=argparse.ArgumentParser(); ap.add_argument('run_dir'); A=ap.parse_args()
tk=Tracker.resume(A.run_dir); C=tk.m['config']
assert tk.m.get('stage2_complete'), "asama 2 tamamlanmamis"            # W4
KNOWN,NPC,SEED = C['known'], C['npc'], C['seed']
np.random.seed(SEED)                                                    # W5

d=np.load(f'{A.run_dir}/arrays.npz')
Xtr,ytr,Xte,yte,Xun = d['Xtr'],d['ytr'],d['Xte'],d['yte'],d['Xun']
lg=np.load(f'{A.run_dir}/logits.npz'); Lte,Lun=lg['Lte'],lg['Lun']
# W9: cip ustu rekabetci ogrenici sunum sirasina duyarli; build_split sinif-bloklu verir
perm=np.random.default_rng(SEED+7).permutation(len(Xtr))
Xtr_s, ytr_s = Xtr[perm], ytr[perm]
tk.note(f"cip ustu ogrenme icin egitim sirasi karistirildi (tohum {SEED+7})")

from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
with set_akida_version(AkidaVersion.v1):
    q=load_quantized_model(f'{A.run_dir}/model_quant.h5'); ak=convert(q)
del q
import akida
from akida import AkidaUnsupervised, FullyConnected
dev=akida.devices()[0]; ak.map(dev,hw_only=True); ak.save(f'{A.run_dir}/model_chip.fbz')

yp_chip=ak.predict_classes(Xte,num_classes=len(KNOWN))
tk.log_closed(yte,yp_chip,KNOWN,tag='chip_dense')
tk.log_chip(ak,dev,timing_batch=Xte)
hw=tk.m['hardware']
print(f"cip dense: {tk.m['closed_set']['chip_dense']['accuracy']*100:.1f}%  pass={hw['n_passes']}  "
      f"NP={hw['total_components']}/{hw['device_total_nps']}  "
      f"{hw['timing']['throughput_img_s_mean']:.0f}+-{hw['timing']['throughput_img_s_std']:.0f} img/s",flush=True)

yp_host=Lte.argmax(1)
tk.log_closed(yte,yp_host,KNOWN,tag='host_quant')
softmax=lambda z:(lambda e:e/e.sum(1,keepdims=True))(np.exp(z-z.max(1,keepdims=True)))
# MLS ve MSP: skor ve karar AYNI fonksiyondan -> standart OSCR varsayimi saglaniyor
tk.log_open(Lte.max(1),Lun.max(1),yte,yp_host,tag='baseline_MLS',score_from_same_model=True)
tk.log_open(softmax(Lte).max(1),softmax(Lun).max(1),yte,yp_host,tag='baseline_MSP',score_from_same_model=True)

ak.pop_layer(); ak.map(dev,hw_only=True)
F=lambda X: ak.forward(X).reshape(len(X),-1).astype(np.float32)
Ftr,Fte,Fun=F(Xtr_s),F(Xte),F(Xun)
tk.note(f"cip oznitelik boyutu {Ftr.shape[1]}, ikili doluluk {Ftr.mean():.4f}")
tk.m['model']['activation_sparsity_spikegen']=float(1-Ftr.mean())
mus=np.stack([Ftr[ytr_s==c].mean(0) for c in range(len(KNOWN))])
Xc=np.concatenate([Ftr[ytr_s==c]-mus[c] for c in range(len(KNOWN))])
P=np.linalg.pinv(np.cov(Xc.T)+np.eye(Ftr.shape[1])*1e-3)
maha=lambda Z: -np.stack([np.einsum('ij,jk,ik->i',Z-mus[c],P,Z-mus[c]) for c in range(len(mus))]).min(0)
# W7: skor cip oznitelikleri uzerinde, karar host modelinden -> standart varsayimdan SAPMA
tk.log_open(maha(Fte),maha(Fun),yte,yp_host,tag='baseline_Mahalanobis',score_from_same_model=False)

# ---- FROZEN_PROTOCOL K1/K3/K4: goreli marj skoru, rastgele-init kontrolu, N tekrar ----
NREP = C.get('n_repeats', 5)

def build_edge(fit_it, seed_off):
    """Kenar katmanini kur; fit_it=False ise EGITILMEMIS (rastgele init) birak."""
    if len(ak.layers) and ak.layers[-1].name == 'edge':
        ak.pop_layer()
    ak.add(FullyConnected(name='edge', units=len(KNOWN)*NPC, activation=False))
    ak.compile(optimizer=AkidaUnsupervised(num_weights=C['num_weights'],
               num_classes=len(KNOWN), learning_competition=C['learning_competition']))
    ak.map(dev, hw_only=True)
    if not fit_it:
        return 0.0
    pm = np.random.default_rng(SEED + 7 + seed_off).permutation(len(Xtr))
    t0 = time.perf_counter(); ak.fit(Xtr[pm], ytr[pm].astype(np.int32))
    return time.perf_counter() - t0

def blocks(X):
    """(N, sinif, NPC) potansiyel tensorunden sinif-blogu maksimumlari."""
    return ak.forward(X).reshape(len(X), len(KNOWN), NPC).max(2)

def score_relative_margin(top):
    """FROZEN_PROTOCOL K1: (top1 - top2) / top1. Olcekten bagimsiz.
    Ham potansiyel girdi atesleme sayisiyla ~%99 karisik oldugu icin gereklidir."""
    srt = np.sort(top, axis=1)[:, ::-1]
    t1 = srt[:, 0]; t2 = srt[:, 1]
    return np.where(t1 > 0, (t1 - t2) / np.maximum(t1, 1e-9), 0.0)

rep = {'ours': [], 'raw_max': [], 'random_init': [], 'closed': [], 'fit_s': [], 'neurons_used': []}
for r in range(NREP):
    # --- rastgele-init kontrolu (K3) ---
    build_edge(False, r)
    tr_top, te_top, un_top = blocks(Xtr), blocks(Xte), blocks(Xun)
    rep['random_init'].append(_auroc(score_relative_margin(te_top), score_relative_margin(un_top)))
    # --- egitilmis ---
    fs = build_edge(True, r)
    te_top, un_top = blocks(Xte), blocks(Xun)
    ks = score_relative_margin(te_top); us = score_relative_margin(un_top)
    kp = te_top.argmax(1)
    rep['ours'].append(_auroc(ks, us))
    rep['raw_max'].append(_auroc(te_top.max(1), un_top.max(1)))
    rep['closed'].append(float((kp == yte).mean()))
    rep['fit_s'].append(fs)
    try:
        thr = ak.layers[-1].get_variable('threshold_learning')
        rep['neurons_used'].append(int((np.asarray(thr) > 0).sum()))
    except Exception:
        rep['neurons_used'].append(None)
    if r == 0:                      # ilk tekrar tam kayit edilir
        tk.log_closed(yte, kp, KNOWN, tag='chip_prototype')
        tk.log_open(ks, us, yte, kp, tag='ours_chip_potential', score_from_same_model=True)
        tk.log_open(te_top.max(1), un_top.max(1), yte, kp, tag='ours_raw_max', score_from_same_model=True)
        ak.save(f'{A.run_dir}/model_chip_edge.fbz')

agg = lambda v: {'mean': float(np.mean(v)), 'std': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                 'values': [float(x) for x in v], 'n': len(v)}
tk.m['open_set']['REPEATS'] = {k: agg(v) for k, v in rep.items() if v and v[0] is not None}
tk.m['training']['on_chip_prototype'] = {
    'n_samples': int(len(Xtr)), 'n_repeats': NREP,
    'seconds_mean': float(np.mean(rep['fit_s'])),
    'ms_per_sample': float(np.mean(rep['fit_s']) / len(Xtr) * 1000),
    'presentation_order_seeded': True,          # BLOCK-1: yalniz SUNUM SIRASI tohumlu
    'prototype_init_seeded': False,             # Akida C++ RNG'sine erisim yok
    'note': 'Akida cip ustu ogrenici tohumlanamiyor; koşu-ici degisim icin N tekrar.'}
print(f"\ncip ustu prototip ({NREP} tekrar, W={C['num_weights']}, NPC={NPC}):", flush=True)
for k in ('ours', 'raw_max', 'random_init', 'closed'):
    a_ = tk.m['open_set']['REPEATS'][k]
    print(f"  {k:12s} {a_['mean']:.4f} +- {a_['std']:.4f}", flush=True)
nu = tk.m['open_set']['REPEATS'].get('neurons_used')
if nu: print(f"  kullanilan noron: {nu['mean']:.0f}/{len(KNOWN)*NPC}", flush=True)

print("\n"+"="*86)
print(f"{'yontem':24s} {'AUROC':>7s} {'FPR@95':>8s} {'OSCR':>7s} {'sans':>6s} {'CCR@1%':>7s} {'kapali':>8s}")
print("="*86)
for tag,cl in (('ours_chip_potential','chip_prototype'),('ours_raw_max','chip_prototype'),
               ('baseline_MLS','host_quant'),('baseline_MSP','host_quant'),
               ('baseline_Mahalanobis','host_quant')):
    o=tk.m['open_set'][tag]
    print(f"{tag:24s} {o['auroc']:7.3f} {o['fpr_at_95tpr']:8.3f} {o.get('oscr_auc',float('nan')):7.3f} "
          f"{o.get('oscr_chance_level',float('nan')):6.3f} {o.get('ccr_at_fpr',{}).get('0.01',float('nan')):7.3f} "
          f"{tk.m['closed_set'][cl]['accuracy']*100:7.1f}%")
print("="*86)
tk.save(stage='stage3')
