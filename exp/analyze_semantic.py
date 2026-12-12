"""A2: semantik mesafe analizi. Yakin ve uzak bilinmeyenler ayri ayri reddediliyor mu?

Bolmeler her birinde TAM IKI uzak bilinmeyen tasiyacak sekilde secilmisti, yani
semantik mesafe kontrollu bir degisken. Bu betik onu kullanir.

Bilinmeyen goruntulerin sinif etiketi kosu dizininde saklanmiyor; bolme yeniden
kurulup SIRA unknown_sha ile DOGRULANIR. Hash tutmazsa betik durur.
"""
import os, sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import roc_auc_score
from data_sample import build_split, to_arrays
from tracker import sha_of_paths
from splits import SUPERCLASS

ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); A=ap.parse_args()

def far_near(known, unknown):
    occupied={SUPERCLASS[c] for c in known}
    return {u:('far' if SUPERCLASS[u] not in occupied else 'near') for u in unknown}

METHODS=['ours_chip_potential','ours_raw_max','baseline_MSP','baseline_MLS','baseline_Mahalanobis']
out={'question':('A2: does the score reject semantically far unknowns more readily than near '
     'ones? Splits carry exactly two far unknowns by construction, so distance is controlled.'),
     'method':('Each confirmatory split is rebuilt with its own recorded configuration. The '
     'reconstructed unknown set is hashed against unknown_sha, and the ORDER is verified '
     'by comparing the reconstructed image array pixel for pixel with the Xun array stored '
     'by the run, because the hash sorts its input and therefore checks only set membership. '
     'Either mismatch aborts. Per-class and pooled near/far AUROC are then computed '
     'against the same known scores the run used.'),
     'per_split':[], 'summary':{}}

for d in sorted(glob.glob('runs/*_CONF_s*')):
    mp=os.path.join(d,'manifest.json')
    if not os.path.exists(mp): continue
    m=json.load(open(mp)); C=m['config']
    known,unknown=C['known'],C['unknown']
    tr,va,te,unk=build_split(known,unknown,k_measured=C['k_measured'],
                             seed=C['seed'])
    # sha_of_paths yollari SIRALIYOR, yani yalniz kumeyi dogrular. Sira icin
    # goruntuleri dogrudan karsilastiriyoruz: Xun kosu dizininde kayitli.
    sha=sha_of_paths([r['path'] for r in unk])
    assert sha==m['data']['unknown_sha'], (
        f"{d}: bilinmeyen KUMESI yeniden uretilemedi\n  beklenen {m['data']['unknown_sha']}\n"
        f"  bulunan  {sha}")
    Xun_ref=np.load(os.path.join(d,'arrays.npz'))['Xun']
    Xun_new,_=to_arrays(unk, C['known']+C['unknown'])
    assert Xun_new.shape==Xun_ref.shape, f"{d}: sekil {Xun_new.shape} != {Xun_ref.shape}"
    assert np.array_equal(Xun_new, Xun_ref), (
        f"{d}: bilinmeyen SIRASI yeniden uretilemedi; piksel dizileri ayni degil")
    # BLOCK (denetim): duplikat goruntu olsaydi piksel esitligi permutasyona acik olurdu.
    flat=Xun_ref.reshape(len(Xun_ref),-1)
    assert len(np.unique(flat,axis=0))==len(flat), (
        f"{d}: bilinmeyen kumede ayni piksel dizisi birden fazla kez var; "
        f"sira dogrulamasi bu durumda permutasyona acik")
    ucls=np.array([r['cls'] for r in unk])
    fn=far_near(known,unknown)
    e={'split':C['split_id'],'run_dir':d,'known':known,'unknown':unknown,
       'distance':fn,'n_far_classes':sum(1 for v in fn.values() if v=='far'),
       'set_verified_by_sha':True,'order_verified_by_pixels':True,'methods':{}}
    for meth in METHODS:
        f=os.path.join(d,f'scores_{meth}.npz')
        if not os.path.exists(f): continue
        z=np.load(f); ks,us=z['known'],z['unknown']
        assert len(us)==len(ucls), f"{d} {meth}: {len(us)} != {len(ucls)}"
        per={}
        for c in unknown:
            mask=ucls==c
            if mask.sum()==0: continue
            per[c]={'n':int(mask.sum()),'distance':fn[c],
                    'auroc':float(roc_auc_score(np.r_[np.ones(len(ks)),np.zeros(int(mask.sum()))],
                                                np.r_[ks,us[mask]])),
                    'mean_score':float(us[mask].mean())}
        pooled={}
        for lab in ('near','far'):
            mask=np.array([fn[c]==lab for c in ucls])
            if mask.sum()==0: continue
            pooled[lab]={'n':int(mask.sum()),
                'auroc':float(roc_auc_score(np.r_[np.ones(len(ks)),np.zeros(int(mask.sum()))],
                                            np.r_[ks,us[mask]])),
                'mean_score':float(us[mask].mean())}
        if 'near' in pooled and 'far' in pooled:
            pooled['far_minus_near_auroc']=pooled['far']['auroc']-pooled['near']['auroc']
        e['methods'][meth]={'per_class':per,'pooled':pooled,
                            'known_mean_score':float(ks.mean())}
    assert e['split'] not in [x['split'] for x in out['per_split']], (
        f"{d}: bolme {e['split']} zaten islendi; yinelenen bolme p degerini sahte sekilde dusurur")
    out['per_split'].append(e)

EXPECTED={5,6,7,8,9}
got={e['split'] for e in out['per_split']}
assert got==EXPECTED, f"onaylayici bolme kumesi {sorted(got)} != {sorted(EXPECTED)}"

import statistics as st
for meth in METHODS:
    diffs=[e['methods'][meth]['pooled'].get('far_minus_near_auroc')
           for e in out['per_split'] if meth in e['methods']]
    diffs=[x for x in diffs if x is not None]
    if not diffs: continue
    import itertools
    obs=abs(st.mean(diffs)); n=len(diffs)
    perm=sum(1 for sg in itertools.product([1,-1],repeat=n)
             if abs(st.mean([a*b for a,b in zip(sg,diffs)]))>=obs-1e-12)/2**n
    out['summary'][meth]={'far_minus_near_auroc':diffs,'mean':st.mean(diffs),
        'std':st.stdev(diffs) if len(diffs)>1 else 0.0,
        'n_positive':sum(1 for x in diffs if x>0),'n':len(diffs),
        'perm_p_two_sided':perm}
# Bagimsizlik: uzak havuzlari bolmeler arasinda TEKRAR EDIYOR. Isaret-permutasyon
# testi bolmeleri degistirilebilir bagimsiz birim sayar; bu varsayim ihlal ediliyor.
import hashlib
pools={}
for e in out['per_split']:
    z=np.load(os.path.join(e['run_dir'],'arrays.npz'))['Xun']
    m2=json.load(open(os.path.join(e['run_dir'],'manifest.json')))
    tr,va,te,unk=build_split(m2['config']['known'],m2['config']['unknown'],
                             k_measured=m2['config']['k_measured'],seed=m2['config']['seed'])
    fn=far_near(m2['config']['known'],m2['config']['unknown'])
    far_idx=[i for i,r in enumerate(unk) if fn[r['cls']]=='far']
    h=hashlib.sha256()
    for i in sorted(far_idx): h.update(z[i].tobytes())
    pools[e['split']]=h.hexdigest()[:16]
uniq={}
for sp,h in pools.items(): uniq.setdefault(h,[]).append(sp)
out['far_pool_identity']={'per_split':pools,'groups':{h:v for h,v in uniq.items()},
  'n_unique_far_pools':len(uniq),'n_splits':len(pools),
  'note':('Splits do not carry independent far pools. The sign-permutation test treats them as '
          'exchangeable independent units, which this violates; its nominal floor of 0.0625 '
          'therefore understates the true floor.')}
# Mekanizma: ham blok maksimumu ATESLEME BUYUKLUGUNE kilitli mi, ve goreli marj
# bunu soküyor mu? Sinif duzeyinde (bolme, sinif) ciftleri havuzlanir.
xs,ys,fars,labels=[],[],[],[]
for e in out['per_split']:
    pc=e['methods']['ours_raw_max']['per_class']
    for c,v in pc.items():
        xs.append(v['mean_score']); ys.append(v['auroc'])
        fars.append(1.0 if v['distance']=='far' else 0.0); labels.append((e['split'],c))
X=np.array(xs); Y=np.array(ys); Fa=np.array(fars)
def r2(design):
    A_=np.c_[np.ones(len(Y)),design]
    beta,*_=np.linalg.lstsq(A_,Y,rcond=None)
    resid=Y-A_@beta
    return float(1-resid@resid/((Y-Y.mean())@(Y-Y.mean()))), beta
r2_mag,b1=r2(X[:,None])
r2_both,b2=r2(np.c_[X,Fa])
# goreli marjin sinif basina kurtardigi/kaybettirdigi
delta={}
for e in out['per_split']:
    raw=e['methods']['ours_raw_max']['per_class']
    rel=e['methods']['ours_chip_potential']['per_class']
    for c in raw:
        delta.setdefault(c,[]).append(rel[c]['auroc']-raw[c]['auroc'])
mean_raw={}
for e in out['per_split']:
    for c,v in e['methods']['ours_raw_max']['per_class'].items():
        mean_raw.setdefault(c,[]).append(v['mean_score'])
out['magnitude_mechanism']={
 'n_class_split_pairs':len(Y),
 'corr_meanRawScore_vs_classAUROC':float(np.corrcoef(X,Y)[0,1]),
 'r2_auroc_from_magnitude_alone':r2_mag,
 'r2_auroc_from_magnitude_plus_far_indicator':r2_both,
 'beta_far_after_controlling_magnitude':float(b2[2]),
 'per_class_mean_raw_score':{c:float(np.mean(v)) for c,v in sorted(mean_raw.items())},
 'per_class_auroc_shift_relative_minus_raw':{c:float(np.mean(v)) for c,v in sorted(delta.items())},
 'distance_of_class':{c:('far' if c in ('btr70','m35','m548') else 'near') for c in sorted(mean_raw)},
 'note':('Pooled over (split, class) pairs for the raw block maximum. If the far indicator adds '
         'no explanatory power once firing magnitude is in the model, the apparent distance '
         'effect is a magnitude effect wearing a distance label.')}
json.dump(out,open(A.out,'w'),indent=1)
print(f"\nMEKANIZMA (n={len(Y)} sinif-bolme cifti)")
print(f"  r(ort ham skor, sinif AUROC) = {out['magnitude_mechanism']['corr_meanRawScore_vs_classAUROC']:+.3f}")
print(f"  R2 yalniz buyukluk            = {r2_mag:.3f}")
print(f"  R2 buyukluk + UZAK gostergesi = {r2_both:.3f}   beta_UZAK = {b2[2]:+.4f}")
print("\n  sinif  ates.buyuklugu  mesafe   goreli marjin AUROC kaymasi")
for c in sorted(mean_raw, key=lambda k:-np.mean(mean_raw[k])):
    print(f"  {c:7s} {np.mean(mean_raw[c]):8.2f}      "
          f"{out['magnitude_mechanism']['distance_of_class'][c]:5s}   {np.mean(delta[c]):+.3f}")
print(f"{len(out['per_split'])} bolme; bilinmeyen KUMESI hash ile, SIRASI piksel piksel dogrulandi\n")
for meth,s in out['summary'].items():
    print(f"  {meth:24s} uzak-yakin AUROC: {s['mean']:+.4f} +- {s['std']:.4f}  "
          f"pozitif {s['n_positive']}/{s['n']}  p={s['perm_p_two_sided']:.4f}  "
          f"{[f'{x:+.3f}' for x in s['far_minus_near_auroc']]}")
