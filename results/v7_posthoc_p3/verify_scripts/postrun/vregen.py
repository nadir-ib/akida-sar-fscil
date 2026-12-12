import numpy as np, json, sys, os
from multiprocessing import Pool
sys.path.insert(0,'/tmp/claude-1000/-home-umut-DEV-Radar-Classification/deec6653-3b73-477b-8374-4e8d13cc9535/scratchpad/v')
from mymetrics import *
REPO='/home/umut/DEV/Radar-Classification'; R=f'{REPO}/runs_v7'; OUT=f'{REPO}/docs/paper/evidence/v7_posthoc_p3'
SR=json.load(open(f'{OUT}/select_rule.json'))
def Wof(cfg,Wv): return int(Wv) if cfg['wf']==1.0 else int(round(cfg['wf']*Wv))
def topw(m,W):
    B=np.zeros(len(m),np.uint8); B[np.argsort(-m,kind='stable')[:W]]=1; return B
def jobA(f):
    z=np.load(f'{R}/EOC_f{f}/feat/f_clite.npz'); Ftr,ytr,Fnp,Fa,Fte,y=z['Ftr'],z['ytr'],z['Fnp'],z['Fnp_aug'],z['Fte'],z['yte']
    Wv=json.load(open(f'{R}/EOC_f{f}/feat/f_clite.json'))['W_vendor']
    runs={(r['rep'],r['K'],r['mode']):r for r in json.load(open(f'{R}/EOC_f{f}/arms/F_sw.json'))['runs']}
    zh=np.load(f'{R}/EOC_f{f}/host/host_aug_scores.npz')
    tgt=json.load(open(f'{OUT}/runs/ref_ncm/f{f}.json'))['chain_target']
    Wsep=Wof(SR['folds'][str(f)]['sep']['chosen'],Wv); Wwn=Wof(SR['folds'][str(f)]['wn']['chosen'],Wv)
    rs={t:json.load(open(f'{OUT}/runs/{t}/f{f}.json')) for t in ('binproto_Wsep','binproto_Wwn')}
    assert rs['binproto_Wsep']['extra']['W']==Wsep and rs['binproto_Wwn']['extra']['W']==Wwn
    mub={c:Ftr[ytr==c].astype(np.float64).mean(0) for c in range(35)}
    out=dict(fold=f,Wv=Wv,Wsep=Wsep,Wwn=Wwn,saved_equal=0,n=0,maxdiff=0.0)
    Xt=Fte.astype(np.float32)
    for rep in (0,11,29):
        sh=runs[(rep,5,'step')]['shots']
        mu=dict(mub); 
        for c,idx in sh.items():
            idx=np.array(idx); X=np.concatenate([Fnp[idx].astype(np.float64),Fa[idx].reshape(-1,Fnp.shape[1]).astype(np.float64)]); mu[int(c)]=X.mean(0)
        for W,tag in ((Wv,'Wv'),(Wsep,'binproto_Wsep'),(Wwn,'binproto_Wwn')):
            B=np.stack([topw(mu[c],W) for c in range(40)],1).astype(np.float32)
            S=Xt@B
            if tag=='Wv':
                out['saved_equal']+=int(np.array_equal(S.astype(np.float16),zh[f'binproto__r{rep}_K5_acq']))
            else:
                m=all_metrics(S,y,tgt[rep]); r=rs[tag]['reps'][rep]
                for k,v in m.items(): out['maxdiff']=max(out['maxdiff'],0 if (np.isnan(v) and np.isnan(r[k])) else abs(v-r[k]))
                out['n']+=1
    return out
def jobB(args):
    f,rep,task=args
    sys.path.insert(0,f'{REPO}/exp'); import v7_posthoc_p3_common as pc
    pc.open_test_gate(f'{REPO}/exp/v7_posthoc_p3_test.py')
    pc.limit_threads(2)
    Z=pc.load_fold(f,False); y=Z['yte']
    d=json.load(open(f'{OUT}/runs/{task}/f{f}.json'))
    if task in ('F_sw_sep','F_sw_wn'):
        cfg=SR['folds'][str(f)][task.split('_')[-1]]['chosen']; opt={}
        assert d['extra']['cfg']==cfg
    else:
        cfg=dict(pc.rc.REGISTERED); opt=d['extra']['options']
    r=pc.rule_run(f,cfg,rep,Z,**opt); S=r['S'].astype(np.float16)
    m=all_metrics(S,y,d['chain_target'][rep]); rr=d['reps'][rep]
    md=max(abs(v-rr[k]) for k,v in m.items() if not np.isnan(v))
    return dict(task=task,fold=f,rep=rep,W=r['W'],NPC=r['NPC'],sha_equal=pc.vc.sha_array(r['Wt'])==rr['final_weight_sha'],maxdiff=md,
                trained_equal=[int(x) for x in (r['TL']>0).reshape(40,r['NPC']).sum(1)]==rr['trained_per_class'])
if __name__=='__main__':
    with Pool(8) as p:
        for o in p.map(jobA,range(8)): print('A',o)
        jobs=[(f,rep,'F_sw_sep') for f in range(8) for rep in (0,29)]+[(f,7,'F_sw_wn') for f in (0,5)]+[(0,3,'F_sw_npc25'),(3,3,'F_sw_ep5'),(6,9,'F_sw_npc5')]
        for o in p.map(jobB,jobs): print('B',o)
