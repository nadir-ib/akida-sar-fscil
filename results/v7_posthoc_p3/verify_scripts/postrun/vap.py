import numpy as np, json, sys
from multiprocessing import Pool
sys.path.insert(0,'/tmp/claude-1000/-home-umut-DEV-Radar-Classification/deec6653-3b73-477b-8374-4e8d13cc9535/scratchpad/v')
from mymetrics import *
REPO='/home/umut/DEV/Radar-Classification'; R=f'{REPO}/runs_v7'; OUT=f'{REPO}/docs/paper/evidence/v7_posthoc_p3'
GRID=[0.125,0.25,0.5,0.75,1.0]
def topw(m,W):
    B=np.zeros(len(m),np.uint8); B[np.argsort(-m,kind='stable')[:W]]=1; return B
def nz(M): n=np.linalg.norm(M,axis=1,keepdims=True); return M/np.where(n>0,n,1)
def job(args):
    f,role,rep=args
    sys.path.insert(0,f'{REPO}/exp'); import v7_posthoc_p3_common as pc; pc.limit_threads(2)
    z=np.load(f'{R}/EOC_f{f}/feat/f_clite.npz'); zc=np.load(f'{R}/EOC_f{f}/feat/c_cont.npz'); meta=json.load(open(f'{R}/EOC_f{f}/feat/f_clite.json'))
    ceil=float(meta['ceil']); i=GRID.index(ceil); c={'lo':GRID[i-1],'c':ceil,'hi':GRID[i+1]}[role]
    ab=lambda X:(np.asarray(X)>np.float16(c)/np.float16(2)).astype(np.uint8)
    A={k:ab(zc['C'+k[1:]]) for k in ('Ftr','Fva','Fnp','Fnp_aug','Fte')}
    Wc=int(np.floor(1.2*np.median(A['Ftr'].sum(1))))
    d=json.load(open(f'{OUT}/runs/ap_{role}/f{f}.json')); ex=d['extra']
    out=dict(f=f,role=role,rep=rep,ceil_ok=ex['ceil']==c,W_ok=ex['W']==Wc,occ_diff=abs(ex['occupancy_train']-A['Ftr'].mean()))
    if role=='c':
        out['agree_maxdiff']=max(abs(ex['bit_agreement'][k]-(A[k]==z[k]).mean()) for k in A)
    y=z['yte']; ytr=z['ytr']; sh=json.load(open(f'{R}/EOC_f{f}/arms/F_sw.json'))['runs']; sh={(r['rep'],r['K'],r['mode']):r for r in sh}[(rep,5,'step')]['shots']
    def means(Ftr,Fnp,Fa):
        mu={k:Ftr[ytr==k].astype(np.float64).mean(0) for k in range(35)}
        for k,idx in sh.items():
            idx=np.array(idx); mu[int(k)]=np.concatenate([Fnp[idx].astype(np.float64),Fa[idx].reshape(-1,Fnp.shape[1]).astype(np.float64)]).mean(0)
        return np.stack([mu[k] for k in range(40)])
    Mb=means(A['Ftr'],A['Fnp'],A['Fnp_aug']); Mc=means(zc['Ctr'],zc['Cnp'],zc['Cnp_aug'])
    S={'ncm':(nz(A['Fte'].astype(np.float64))@nz(Mb).T).astype(np.float32),
       'ncm_cont':(nz(zc['Cte'].astype(np.float64))@nz(Mc).T).astype(np.float32),
       'binproto':(A['Fte'].astype(np.float32)@np.stack([topw(m,Wc) for m in Mb],1).astype(np.float32))}
    Z=pc.load_fold.__wrapped__(f) if hasattr(pc.load_fold,'__wrapped__') else None
    pc.open_test_gate(f'{REPO}/exp/v7_posthoc_p3_test.py'); Zf=pc.load_fold(f,False,cont=True); Ap=pc.approx_fold(Zf,c)
    S['F_sw']=pc.rule_run(f,pc.rc.REGISTERED,rep,Ap,W=Ap['W'])['S']
    t=min(default(M.astype(np.float64),y)[0] for M in S.values())
    rr=d['reps'][rep]; md=abs(t-rr['target'])
    for nm,M in S.items():
        m=all_metrics(M,y,t)
        for k,v in m.items(): md=max(md,abs(v-rr[nm][k]))
    out['maxdiff']=md
    return out
if __name__=='__main__':
    jobs=[(f,r,rep) for f in range(8) for r in ('lo','c','hi') for rep in (0,17)]
    with Pool(12) as p:
        res=p.map(job,jobs)
    for o in res: print(o)
    print('n',len(res),'all ceil ok',all(o['ceil_ok'] for o in res),'all W ok',all(o['W_ok'] for o in res),'max metric diff',max(o['maxdiff'] for o in res),'max agree diff',max(o.get('agree_maxdiff',0) for o in res))
