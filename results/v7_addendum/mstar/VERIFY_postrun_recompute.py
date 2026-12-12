# Independent recomputation for V7-M (no import of repo code).
import json, sys, numpy as np
from scipy import stats
RUN='/home/umut/DEV/Radar-Classification/runs_v7_addendum_mstar/MSTAR'
RES=json.load(open('/home/umut/DEV/Radar-Classification/docs/paper/evidence/v7_addendum/mstar/mstar_result.json'))
INJECT = len(sys.argv) > 1 and sys.argv[1] == 'inject'
Z=np.load(f'{RUN}/feat/f_clite.npz'); Fte=Z['Fte'].astype(np.int64); y=Z['yte'].astype(int)
NB, NC, NPC = 4, 10, 10
ORDER=[4,5,6,7,8,9]
def tie_credit(S, yy):
    mx=S.max(1,keepdims=True); im=(S==mx); return im[np.arange(len(yy)),yy]/im.sum(1)
def acc_seen(S, seen, kind):
    keep=np.isin(y,seen); Ss=S[keep][:,seen]; pos={c:i for i,c in enumerate(seen)}; yp=np.array([pos[c] for c in y[keep]])
    if kind=='exp': return 100*tie_credit(Ss,yp).mean()
    return 100*(Ss.argmax(1)==yp).mean()
def chip_scores(packed):
    W=np.unpackbits(packed,axis=0,count=2048).astype(np.int64)  # (2048,100)
    P=Fte@W
    return P.reshape(len(P),NC,NPC).max(2).astype(np.float64)
def curves(get_S):
    A={'exp':[], 'argmax':[]}
    for r in range(10):
        a={'exp':[], 'argmax':[]}
        for s in range(7):
            S=get_S(r,s); seen=list(range(NB))+ORDER[:s]
            for k in a: a[k].append(acc_seen(S,seen,k))
        for k in a: A[k].append(a[k])
    return {k:np.array(v) for k,v in A.items()}
def rel(a,b): return abs(a-b)
report=[]
def cmp(name, mine, theirs, tol=1e-9):
    d=abs(mine-theirs); ok=d<=tol; report.append(ok)
    print(f"{'MATCH' if ok else 'MISMATCH'} {name}: mine={mine:.10f} result={theirs:.10f} |d|={d:.2e}")
# ---- chip arms
Wz={a:np.load(f'{RUN}/arms/{a}_weights.npz') for a in ('F','F_sw','F_sw_alt')}
if INJECT:  # flip one bit in one F weight array -> recompute must differ
    d=dict(Wz['F']); k='r3_K5_seq_s6'; x=d[k].copy(); x[0,0]^=0xFF; d[k]=x; Wz['F']=d
C={a:curves(lambda r,s,a=a: chip_scores(Wz[a][f'r{r}_K5_seq_s{s}'])) for a in Wz}
print('n trials', C['F']['exp'].shape)
for a in C:
    T=RES['tables'][a]
    cmp(f'{a} AvgAcc tie', C[a]['exp'].mean(1).mean(), T['avg_acc']['mean'])
    cmp(f'{a} PD tie', (C[a]['exp'][:,0]-C[a]['exp'][:,-1]).mean(), T['pd']['mean'])
    cmp(f'{a} AvgAcc argmax', C[a]['argmax'].mean(1).mean(), T['avg_acc_argmax']['mean'])
    cmp(f'{a} PD argmax', (C[a]['argmax'][:,0]-C[a]['argmax'][:,-1]).mean(), T['pd_argmax']['mean'])
    for s in range(7): cmp(f'{a} A{s+1} tie', C[a]['exp'][:,s].mean(), T['A_mean'][s])
# ---- NCM(aug) rebuilt from features
H=json.load(open(f'{RUN}/host/host_aug.json')); seq={r['rep']:r for r in H['runs'] if r['mode']=='seq'}
Ftr=Z['Ftr'].astype(np.float64); ytr=Z['ytr']; Fnp=Z['Fnp'].astype(np.float64); Fa=Z['Fnp_aug'].astype(np.float64)
def nz(M): return M/np.maximum(np.linalg.norm(M,axis=-1,keepdims=True),1e-12)
Qn=nz(Fte.astype(np.float64)); hs=np.load(f'{RUN}/host/host_aug_scores.npz')
ncm_final={}; maxdiff=0
for r in range(10):
    sh=seq[r]['shots']; protos=[Ftr[ytr==c].mean(0) for c in range(NB)]
    for c in ORDER:
        idx=sh[str(c)]; X=np.concatenate([Fnp[idx], Fa[idx].reshape(-1,2048)]); assert len(X)==25
        protos.append(X.mean(0))
    S=Qn@nz(np.stack(protos)).T
    ncm_final[r]=S
    maxdiff=max(maxdiff, np.abs(S.astype(np.float32)-hs[f'ncm__r{r}_K5_acq']).max())
print('NCM rebuilt vs saved scores max |d| (float32):', maxdiff)
# per-session NCM: order-free -> final prototypes restricted to seen columns
# use float32 like saved
N=curves(lambda r,s: ncm_final[r].astype(np.float32).astype(np.float64))
T=RES['tables']['host_aug:ncm']
cmp('NCM(aug) AvgAcc tie', N['exp'].mean(1).mean(), T['avg_acc']['mean'], 1e-6)
cmp('NCM(aug) PD tie', (N['exp'][:,0]-N['exp'][:,-1]).mean(), T['pd']['mean'], 1e-6)
cmp('NCM(aug) AvgAcc argmax', N['argmax'].mean(1).mean(), T['avg_acc_argmax']['mean'], 1e-6)
for s in range(7): cmp(f'NCM A{s+1}', N['exp'][:,s].mean(), T['A_mean'][s], 1e-6)
# ---- frontier, brute force
def frontier(S):
    isb=y<NB; mb=S[:,:NB].max(1); mn=S[:,NB:].max(1); t=np.unique(mb-mn)
    betas=np.concatenate([[t[0]-1], np.sort(np.concatenate([t, (t[:-1]+t[1:])/2, [t[-1]+1]]))])
    B=[];Nn=[]
    for b in betas:
        S2=S.copy(); S2[:,NB:]+=b; cr=tie_credit(S2,y); B.append(100*cr[isb].mean()); Nn.append(100*cr[~isb].mean())
    return np.array(betas),np.array(B),np.array(Nn)
def ausuc(B,N):
    x=B[::-1]/100; v=N[::-1]/100; return np.sum((x[1:]-x[:-1])*(v[1:]+v[:-1])/2)
def new_at(B,N,x,tol=1e-9):
    best=np.nan
    for k in range(len(B)-1):
        b0,b1,n0,n1=B[k],B[k+1],N[k],N[k+1]
        if abs(b0-x)<=tol: best=np.nanmax([best,n0])
        if abs(b1-x)<=tol: best=np.nanmax([best,n1])
        if b0-tol>x>b1+tol: best=np.nanmax([best, n0+(n1-n0)*(b0-x)/(b0-b1)])
    return best
def default(S):
    cr=tie_credit(S,y); return 100*cr[y<NB].mean(), 100*cr[y>=NB].mean()
au_c=[];au_h=[];d1=[];d2=[]
for r in range(10):
    Sc=chip_scores(Wz['F'][f'r{r}_K5_seq_s6']); Sh=hs[f'ncm__r{r}_K5_acq'].astype(np.float64)
    _,Bc,Nc=frontier(Sc); _,Bh,Nh=frontier(Sh)
    au_c.append(ausuc(Bc,Nc)); au_h.append(ausuc(Bh,Nh))
    bc,nc=default(Sc); bh,nh=default(Sh)
    d1.append(new_at(Bc,Nc,bh)-nh); d2.append(nc-new_at(Bh,Nh,bc))
M=RES['matched_base_F_vs_ncm_aug']
cmp('AUSUC chip', np.mean(au_c), M['ausuc_chip']['mean'], 1e-9)
cmp('AUSUC ncm', np.mean(au_h), M['ausuc_ncm']['mean'], 1e-9)
dd=np.array(au_c)-np.array(au_h); cmp('AUSUC diff', dd.mean(), M['ausuc_diff']['mean'], 1e-9)
h=stats.t.ppf(.975,9)*dd.std(ddof=1)/np.sqrt(10); cmp('AUSUC diff CI lo', dd.mean()-h, M['ausuc_diff']['ci95_trials'][0], 1e-9)
d1=np.array(d1); d2=np.array(d2); print('n finite d1,d2', np.isfinite(d1).sum(), np.isfinite(d2).sum())
cmp('chip new at NCM base - NCM new', np.nanmean(d1), M['chip_new_at_ncm_base_minus_ncm_new']['mean'], 1e-7)
cmp('chip new - NCM new at chip base', np.nanmean(d2), M['chip_new_minus_ncm_new_at_chip_base']['mean'], 1e-7)
h=stats.t.ppf(.975,9)*d1.std(ddof=1)/np.sqrt(10); print('d1 CI', d1.mean()-h, d1.mean()+h, 'result', M['chip_new_at_ncm_base_minus_ncm_new']['ci95_trials'])
print('per-trial d1', np.round(d1,3)); print('per-trial d2', np.round(d2,3)); print('per-trial ausuc diff', np.round(dd,4))
# ---- HW-SW at A7
hw=C['F']['exp'][:,-1]-C['F_sw']['exp'][:,-1]; sw=C['F_sw']['exp'][:,-1]-C['F_sw_alt']['exp'][:,-1]
Hm=RES['hw_minus_sw']['A7']
cmp('HW-SW A7', hw.mean(), Hm['F_minus_F_sw']['mean']); cmp('SW-SWalt A7', sw.mean(), Hm['F_sw_minus_F_sw_alt']['mean'])
h=stats.t.ppf(.975,9)*hw.std(ddof=1)/np.sqrt(10); cmp('HW-SW A7 CI hi', hw.mean()+h, Hm['F_minus_F_sw']['ci95_trials'][1])
print('HW-SW A7 per trial', np.round(hw,3))
# ---- placement row for F
pl=[p for p in RES['placement_FCPC_table5']['rows'] if p['method']=='F (chip)'][0]
cmp('placement F avg argmax', C['F']['argmax'].mean(1).mean(), pl['avg_acc'])
cmp('placement F PD argmax', (C['F']['argmax'][:,0]-C['F']['argmax'][:,-1]).mean(), pl['pd'])
print(f'TOTAL compared {len(report)}; mismatches {report.count(False)}')
