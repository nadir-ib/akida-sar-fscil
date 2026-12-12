import sys, json, numpy as np
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_posthoc_p3_common as pc
vp=pc.vp
P=json.load(open('/home/umut/DEV/Radar-Classification/docs/paper/evidence/v7_posthoc/posthoc.json'))
names=[('binproto','host'),('ncm','host'),('F_sw','arm'),('F','arm'),('ncm_cont','host')]
A={n:{m:np.zeros((8,30)) for m in ('ausuc','new_common','wn','new0','base0','ha0')} for n,_ in names}
tg_all=[]
for f in pc.FOLDS:
    Z={'Fte':None,'yte':np.load(pc.feat_path(f))['yte']}
    tg=pc.chain_target(f,Z); tg_all.append(tg.mean())
    for n,k in names:
        for rep in range(30):
            r=pc.rep_metrics(pc.saved_scores(f,k,n,rep),Z['yte'],tg[rep])
            for m in A[n]: A[n][m][f,rep]=r[m]
pub=P['R3_decomposition']
print('common target fold means max diff', np.max(np.abs(np.array(tg_all)-np.array(pub['common_base_target_fold_means']))))
mp={'binproto':'binary prototype(aug)','ncm':'binary NCM(aug)','F_sw':'F_sw','F':'F chip','ncm_cont':'continuous NCM(aug)'}
for n in A:
    pl=pub['member_levels_fold_means']['per_fold'][mp[n]]
    for m,pm in (('ausuc','ausuc'),('new_common','common_new'),('wn','wn'),('new0','new0'),('base0','base0'),('ha0','ha0')):
        mine=A[n][m].mean(1)/ (100 if m=='ausuc' else 1)
        print(n,m,'max|diff| per-fold vs published', float(np.max(np.abs(mine-np.array(pl[pm])))))
for a,b in (('F_sw','binproto'),('F','binproto'),('F_sw','ncm'),('ncm','ncm_cont')):
    for m in ('ausuc','new_common','wn'):
        s=pc.summarize_diff(A[a][m],A[b][m]); print(a,'-',b,m,round(s['mean'],4),[round(x,4) for x in s['ci95']],s['n_neg'],s.get('nan_repeats_total'))
for st in pub['steps']:
    if st['step'] in ('binary prototype(aug) -> F_sw','binary NCM(aug) -> F_sw','binary prototype(aug) -> F chip','continuous NCM(aug) -> binary NCM(aug)'):
        print('PUB',st['step'],'AUSUC',st['AUSUC_diff']['mean']*100,[x*100 for x in st['AUSUC_diff']['ci95']],'common',st['matched_new_at_common_base_diff']['mean'],st['matched_new_at_common_base_diff']['ci95'],'wn',st['within_new_diff']['mean'],st['within_new_diff']['ci95'])
