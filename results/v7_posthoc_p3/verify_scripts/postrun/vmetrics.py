import numpy as np, json, sys
from multiprocessing import Pool
sys.path.insert(0,'/tmp/claude-1000/-home-umut-DEV-Radar-Classification/deec6653-3b73-477b-8374-4e8d13cc9535/scratchpad/v')
from mymetrics import *
R='/home/umut/DEV/Radar-Classification/runs_v7'; OUT='/home/umut/DEV/Radar-Classification/docs/paper/evidence/v7_posthoc_p3'
ARMS=['F_sw','F','F1_sw']; HOST=['ncm','binproto','ncm_cont','multiproto10','teen','slda','fecam','ridge','logreg','fecam_cont']+[h+'_default' for h in ['teen','slda','fecam','ridge','logreg','fecam_cont']]
CHAIN=[('host','ncm_cont'),('host','ncm'),('host','binproto'),('host','multiproto10'),('arm','F1_sw'),('arm','F_sw'),('arm','F')]
def job(f):
    y=np.load(f'{R}/EOC_f{f}/feat/f_clite.npz')['yte']
    zh=np.load(f'{R}/EOC_f{f}/host/host_aug_scores.npz'); za={a:np.load(f'{R}/EOC_f{f}/arms/{a}_scores.npz') for a in ARMS}
    get=lambda k,n,rep: (za[n][f'r{rep}_K5_acq'] if k=='arm' else zh[f'{n}__r{rep}_K5_acq'])
    tgt=[min(default(get(k,n,rep),y)[0] for k,n in CHAIN) for rep in range(30)]
    ref=json.load(open(f'{OUT}/runs/ref_ncm/f{f}.json'))['chain_target']
    res=dict(fold=f, tgt_maxdiff=float(np.max(np.abs(np.array(tgt)-np.array(ref)))), maxdiff={}, n=0)
    for k,names in (('arm',ARMS),('host',HOST)):
        for n in names:
            run=json.load(open(f'{OUT}/runs/ref_{n}/f{f}.json'))['reps']; md={}
            for rep in range(30):
                m=all_metrics(get(k,n,rep),y,tgt[rep]); res['n']+=1
                for key,v in m.items():
                    w=run[rep][key]; dd=0.0 if (np.isnan(v) and np.isnan(w)) else abs(v-w)
                    md[key]=max(md.get(key,0),dd)
            res['maxdiff'][n]=md
    # ap_chip: same learners on chip bits, own target
    run=json.load(open(f'{OUT}/runs/ap_chip/f{f}.json'))['reps']; md={}
    for rep in range(30):
        Ms={'ncm_cont':get('host','ncm_cont',rep),'ncm':get('host','ncm',rep),'binproto':get('host','binproto',rep),'F_sw':get('arm','F_sw',rep)}
        t=min(default(M,y)[0] for M in Ms.values()); md['target']=max(md.get('target',0),abs(t-run[rep]['target']))
        for nm,M in Ms.items():
            m=all_metrics(M,y,t)
            for key,v in m.items(): md[key]=max(md.get(key,0),abs(v-run[rep][nm][key]))
    res['maxdiff']['ap_chip']=md
    return res
if __name__=='__main__':
    with Pool(8) as p: rs=p.map(job,range(8))
    tot=0; worst={}
    for r in rs:
        tot+=r['n']; print('fold',r['fold'],'chain target max|diff|',r['tgt_maxdiff'])
        for n,md in r['maxdiff'].items():
            for k,v in md.items(): worst[(n,k)]=max(worst.get((n,k),0),v)
    print('matrices recomputed',tot,'+ ap_chip 4x240')
    for (n,k),v in sorted(worst.items(),key=lambda x:-x[1])[:12]: print('worst',n,k,v)
    print('global max |diff|',max(worst.values()))
