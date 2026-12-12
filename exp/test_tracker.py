"""Tracker dogrulama — metrik testleri. Denetim bulgusu: eski paketin T1'i kodun KENDI
varsayimini tekrarliyordu ve dogru duzeltmeyi aktif olarak ENGELLIYORDU. Bu surumde
MAC testi gercek bir Akida modelinden alinan katman verisine karsi kurulur.

Ortam testleri (donanim varligi, surum) ayri dosyada — metrik mantigini makineye baglamamak icin.
"""
import os, sys, json
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tracker import Tracker, analytic_macs

F=[]
def ok(c, msg):
    print(("  GECTI  " if c else "  KALDI  ")+msg); F.append(not c); return c

print("="*70); print("T1 — analytic_macs, GERCEK Akida katman verisine karsi"); print("="*70)
# Gercek donusturulmus modelden alinmis katman kaydi (manifest'ten):
# separable_conv2d: in [64,64,32] -> out [32,32,64], MaxPool stride 2, kernel 3x3
li=[{'name':'s','type':'SeparableConvolutional','input_dims':[64,64,32],'output_dims':[32,32,64],
     'pool_type':'1','pooling_stride_x':2,'pooling_stride_y':2,
     'kernel_height':3,'kernel_width':3}]
tot,per,bd=analytic_macs(li)
# Havuzlama ONCESI uzamsal 64x64: dw=64*64*32*9=1179648 ; pw=64*64*32*64=8388608
exp=64*64*32*9 + 64*64*32*64
ok(tot==exp, f"havuzlamali separable: {tot} == havuzlama-oncesinden {exp}")
ok(bd['s']['depthwise']==64*64*32*9, f"depthwise ayri sozlukte: {bd['s']['depthwise']}")
ok(bd['s']['pointwise']==64*64*32*64, f"pointwise ayri sozlukte: {bd['s']['pointwise']}")
ok(sum(per.values())==tot, f"per{{}} toplami == total ({sum(per.values())}) — CIFT SAYIM YOK")
# GAP katmani: in [8,8,256] -> out [1,1,512]
li=[{'name':'g','type':'SeparableConvolutional','input_dims':[8,8,256],'output_dims':[1,1,512],
     'pool_type':'2','pooling_stride_x':-1,'pooling_stride_y':-1,'kernel_height':3,'kernel_width':3}]
tot,_,_=analytic_macs(li); exp=8*8*256*9 + 8*8*256*512
ok(tot==exp, f"GAP katmani girdi cozunurlugunden: {tot} == {exp}")
# Havuzlamasiz conv
li=[{'name':'c','type':'InputConvolutional','input_dims':[128,128,1],'output_dims':[64,64,32],
     'pool_type':'0','pooling_stride_x':-1,'pooling_stride_y':-1,'kernel_height':3,'kernel_width':3}]
tot,_,_=analytic_macs(li); ok(tot==64*64*1*32*9, f"stride'li conv (havuz yok): {tot}")
# 5x5 kernel — sabit 9 kullanilmadigini kanitlar
li=[{'name':'k','type':'InputConvolutional','input_dims':[32,32,3],'output_dims':[32,32,8],
     'pool_type':'0','pooling_stride_x':-1,'pooling_stride_y':-1,'kernel_height':5,'kernel_width':5}]
tot,_,_=analytic_macs(li); ok(tot==32*32*3*8*25, f"5x5 kernel: {tot} == {32*32*3*8*25} (sabit 9 degil)")

print(); print("="*70); print("T2 — OSCR, bilinen cevaplar"); print("="*70)
tk=Tracker('SELFTEST',{'amac':'dogrulama'})
# Mukemmel: tum bilinenler dogru + tam ayrik skor -> OSCR = 1.0
# Sonlu orneklemde hata O(1/N): N=300 ile 1.0'a yakinsamali
N=300
r=tk.log_open(list(range(1000,1000+N)),list(range(N)),np.arange(N)%5,np.arange(N)%5,tag='oscr_mukemmel')
ok(r['oscr_auc']>0.99, f"mukemmel OSCR (N={N}) = {r['oscr_auc']:.4f} > 0.99")
r=tk.log_open([10.,11.,12.],[1.,2.,3.],np.array([0,1,2]),np.array([0,1,2]),tag='oscr_kucuk_N')
ok(0.9<r['oscr_auc']<1.0, f"N=3'te O(1/N) hatasi bekleniyor: {r['oscr_auc']:.4f}")
# Kapali dogruluk 1/3, skor mukemmel -> tavan 1/3
r=tk.log_open([10.,11.,12.],[1.,2.,3.],np.array([0,1,2]),np.array([0,0,0]),tag='oscr_kismi')
ok(r['oscr_auc']<=1/3+1e-9, f"kismi OSCR = {r['oscr_auc']:.6f} <= tavan 0.3333")
ok(abs(r['oscr_ceiling']-1/3)<1e-9, f"tavan = kapali dogruluk = {r['oscr_ceiling']:.4f}")
# Tum skorlar esit + hepsi dogru -> bag kuralinda bilinen sayilmaz, bilinmeyen kabul edilir
r=tk.log_open([5.,5.,5.],[5.,5.,5.],np.array([0,1,2]),np.array([0,1,2]),tag='oscr_dejenere')
ok(r['oscr_auc']<=r['oscr_ceiling']+1e-9, f"dejenere durumda tavan asilmiyor ({r['oscr_auc']:.4f})")
ok(r['n_unique_scores']==1, "tek benzersiz skor tespit edildi")
# ASIMETRI: bag varken KATI > kullanildiginin kaniti
r=tk.log_open([5.,5.,9.],[5.,5.,1.],np.array([0,1,2]),np.array([0,1,2]),tag='oscr_asimetri')
# t=5'te: CCR = (skor>5) = 1/3 ; FPR = (skor>=5) = 2/3.  Simetrik >= olsaydi CCR=1.0 olurdu.
# Simetrik >= olsaydi bag noktasinda CCR 1.0 olurdu; KATI > ile dusuk kalir
mx=max(c for c,f in zip(r['oscr_curve']['ccr'],r['oscr_curve']['fpr']) if f<=2/3+1e-9)
ok(mx<1.0, f"bag noktasinda CCR={mx:.4f} < 1.0 (KATI > kullaniliyor, >= olsaydi 1.0)")

print(); print("="*70); print("T3 — AUROC / FPR@95TPR bilinen cevaplar + sklearn"); print("="*70)
from sklearn.metrics import roc_auc_score
r=tk.log_open([10,11,12],[1,2,3],tag='ayrik');   ok(abs(r['auroc']-1.0)<1e-12, f"tam ayrik {r['auroc']}")
r=tk.log_open([5,5,5],[5,5,5],tag='esit');       ok(abs(r['auroc']-0.5)<1e-12, f"tam esit {r['auroc']}")
r=tk.log_open([1,2,3],[10,11,12],tag='ters');    ok(abs(r['auroc']-0.0)<1e-12, f"ters {r['auroc']}")
# FPR@95TPR bilinen cevap: 100 bilinen 100..199, 100 bilinmeyen 0..99 -> tam ayrik, FPR=0
r=tk.log_open(list(range(100,200)),list(range(100)),tag='fpr_ayrik')
ok(r['fpr_at_95tpr']==0.0, f"tam ayrikta FPR@95TPR = {r['fpr_at_95tpr']} == 0")
# Yarisi ortusen
r=tk.log_open(list(range(50,150)),list(range(100)),tag='fpr_yarim')
ok(0.4<r['fpr_at_95tpr']<0.6, f"yari ortusmede FPR@95TPR = {r['fpr_at_95tpr']:.3f} ~ 0.5")
rng=np.random.default_rng(7)
for i in range(3):
    k=rng.integers(0,40,150).astype(float); u=rng.integers(0,25,400).astype(float)
    r=tk.log_open(k,u,tag=f'rnd{i}')
    ref=roc_auc_score(np.r_[np.ones(len(k)),np.zeros(len(u))], np.r_[k,u])
    ok(abs(r['auroc']-ref)<1e-12, f"rnd{i} sklearn ile birebir")

print(); print("="*70); print("T4 — log_chip, GERCEK cip modeli uzerinde"); print("="*70)
fbz='/home/umut/DEV/Radar-Classification/runs/20260917_222957_osr_split0/model_chip.fbz'
if os.path.exists(fbz):
    import akida
    m=akida.Model(fbz); dev=akida.devices()[0]; m.map(dev,hw_only=True)
    tk.log_chip(m,dev,timing_batch=None)
    mm=tk.m['model']
    # Keras referansi: bu mimaride 448.000 agirlik
    ok(mm['footprint_weight_bytes']>1e5, f"ayak izi {mm['footprint_weight_bytes']:.0f} B (>1e5, 38x hata duzeldi)")
    nw=sum(l['n_weights'] for l in mm['layers'] if l['n_weights'])
    ok(nw==448000, f"toplam agirlik {nw} == 448000 (Keras referansi)")
    sep=[l for l in mm['layers'] if 'Separable' in l['type']]
    ok(all(len(l['weight_vars'])>=2 for l in sep), f"separable katmanlar 2 agirlik degiskeni tasiyor ({len(sep)} katman)")
    # Denetci bagimsiz olarak 37.215.232 olctu (katman katman, parametre sayisi capraz kontrollu)
    ok(mm['total_macs_analytic']==37215232,
       f"MAC {mm['total_macs_analytic']:,} == 37.215.232 (denetci referansi)")
    ok(0<=mm['overall_connection_sparsity']<1, f"baglanti seyrekligi {mm['overall_connection_sparsity']:.4f}")
else:
    ok(False, f"cip modeli bulunamadi: {fbz} — B2/B3 dogrulamasi KOSULMADI")

print(); print("="*70); print("T5 — kapali kume"); print("="*70)
yt=np.array([0,0,1,1,2,2])
tk.log_closed(yt,yt,['a','b','c'],tag='mukemmel')
ok(tk.m['closed_set']['mukemmel']['accuracy']==1.0,"mukemmel dogruluk")
tk.log_closed(yt,np.array([0,1,1,1,2,2]),['a','b','c'],tag='bir_hata')
ok(abs(tk.m['closed_set']['bir_hata']['accuracy']-5/6)<1e-12,"bir hata")
ok(sum(map(sum,tk.m['closed_set']['bir_hata']['confusion_matrix']))==6,"matris toplami")

print(); print("="*70); print("T6 — kayit / devam / asama bayraklari"); print("="*70)
d=tk.save(stage='stage_test')
j=json.load(open(f'{d}/manifest.json'))
ok(j.get('stage_test_complete') is True, "asama bayragi yazildi")
ok('stage_test' in j.get('stage_durations',{}), "asama suresi kaydedildi")
d1=j['duration_sec']
tk2=Tracker.resume(d); tk2.save(stage='stage_test2')
j2=json.load(open(f'{d}/manifest.json'))
ok(j2['duration_sec']>=d1, f"sure BIRIKIYOR, ezilmiyor ({d1} -> {j2['duration_sec']})")
ok(j2.get('stage_test_complete') is True and j2.get('stage_test2_complete') is True,
   "onceki asama bayragi korundu")
ok(os.path.exists(f'{d}/scores_rnd0.npz'), "ham skorlar yazildi")

print(); print("="*70)
n=sum(F); print(f"SONUC: {len(F)-n}/{len(F)} gecti" + ("" if n==0 else f"  — {n} BASARISIZ"))
print("="*70)
sys.exit(1 if n else 0)
