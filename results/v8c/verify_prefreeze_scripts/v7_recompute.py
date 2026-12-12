# Recompute H6/H1/H3 with V8-C analysis code on V7 saved scores (V7 test_30, already used) and compare per fold to V7 posthoc.json
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp/v8c'); sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v8c_analysis as A, v8c_common as v8, v7_posthoc as vp
R='/home/umut/DEV/Radar-Classification/runs_v7'
def fold(f):
    y=np.load(f'{R}/EOC_f{f}/feat/f_clite.npz')['yte'].astype(np.int64)
    files={'host':np.load(f'{R}/EOC_f{f}/host/host_aug_scores.npz')}
    for a in ('F','F_sw','F1_sw'): files[a]=np.load(f'{R}/EOC_f{f}/arms/{a}_scores.npz')
    wt=v8.type_weights(y); out={k:[] for k in ('H6','H1','H3','H6u','maxdiff_frontier')}
    for r in range(30):
        d0,lev,au={},{},{}
        for nm,src,name in A.CHAIN:
            S=A.S_of(files,src,name,r,5)
            _,B,N=A.wfrontier(S,y,wt); _,B7,N7,_=vp.exact_frontier(S,y)
            out['maxdiff_frontier'].append(max(np.abs(B-B7).max(),np.abs(N-N7).max()))
            lev[nm]=vp.levels(B,N); au[nm]=100*vp.ausuc(B,N); d0[nm]=A.wdefault(S,y,wt)
        tgt=min(d0[nm][0] for nm,_,_ in A.CHAIN)
        at=lambda nm,b: float(vp.new_at_exact(lev[nm],b)[0])
        out['H6'].append(d0['F'][1]-at('ncm',d0['F'][0])); out['H1'].append(au['F']-au['ncm']); out['H3'].append(at('F_sw',tgt)-at('binproto',tgt))
    return f,{k:(float(np.nanmean(v)) if k!='maxdiff_frontier' else float(np.max(v))) for k,v in out.items()}, int(np.isnan(out['H6']).sum())
if __name__=='__main__':
    with Pool(4) as p: res=dict((f,(d,n)) for f,d,n in p.map(fold, range(8)))
    P=json.load(open('/home/umut/DEV/Radar-Classification/docs/paper/evidence/v7_posthoc/posthoc.json'))
    h6=P['S11_exact_vs_grid81']['by_K']['K5']['chip_new_minus_host_new_at_chip_base']['exact']['per_fold']
    h1=[x*100 for x in next(c for c in P['AUSUC']['comparisons'] if c['earlier']=='binary NCM(aug)' and c['later']=='F chip')['diff']['per_fold']]
    st=next(s for s in P['R3_decomposition']['steps'] if s['earlier']=='binary prototype(aug)' and s['later']=='F_sw')
    print('step keys', list(st.keys()))
    h3=st['matched_new_at_common_base_diff']['per_fold']
    for f in range(8):
        d,n=res[f]; print(f, 'H6 %.10f vs %.10f | H1 %.10f vs %.10f | H3 %.10f vs %.10f | frontier maxdiff %.2e | H6 nan reps %d'%(d['H6'],h6[f],d['H1'],h1[f],d['H3'],h3[f],d['maxdiff_frontier'],n))
    for k,ref in (('H6',h6),('H1',h1),('H3',h3)):
        v=np.array([res[f][0][k] for f in range(8)]); print(k,'max abs diff',np.abs(v-np.array(ref)).max(),'mean',v.mean(), 'p_less', A.one_sided(v)['p_one_sided'], A.one_sided(v)['ci95'])
