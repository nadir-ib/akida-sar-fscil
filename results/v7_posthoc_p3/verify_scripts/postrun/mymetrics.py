# Independent readout implementation (verifier's own code; does not import project modules).
import numpy as np
NB=35
def tie(S,y):
    mx=S.max(1,keepdims=True); A=(S==mx); return A[np.arange(len(y)),y]/A.sum(1)
def default(S,y,nb=NB):
    c=tie(S,y); b=y<nb; return 100*c[b].mean(),100*c[~b].mean()
def wn(S,y,nb=NB):
    m=y>=nb; return 100*tie(S[m][:,nb:],y[m]-nb).mean()
def path(S,y,nb=NB):
    """vertices of the base/new curve in increasing offset beta (points)."""
    S=np.asarray(S,np.float64); n=len(y); r=np.arange(n); isb=y<nb
    g=S[:,:nb].max(1); h=S[:,nb:].max(1); kb=(S[:,:nb]==g[:,None]).sum(1); kn=(S[:,nb:]==h[:,None]).sum(1)
    sy=S[r,y]; okb=isb&(sy==g); okn=(~isb)&(sy==h); d=g-h
    U=np.unique(d); nbs=isb.sum(); nns=(~isb).sum()
    # sort rows by d
    o=np.argsort(d,kind='stable'); ds=d[o]
    bo=np.where(okb,1/kb,0)[o]; bt=np.where(okb,1/(kb+kn),0)[o]; no=np.where(okn,1/kn,0)[o]; nt=np.where(okn,1/(kb+kn),0)[o]
    cbo=np.concatenate([[0],np.cumsum(bo)]); cno=np.concatenate([[0],np.cumsum(no)])
    cbt=np.concatenate([[0],np.cumsum(bt)]); cnt=np.concatenate([[0],np.cumsum(nt)])
    lo=np.searchsorted(ds,U,'left'); hi=np.searchsorted(ds,U,'right')
    totb=cbo[-1]
    Bs=[totb]; Ns=[0.0]
    for j in range(len(U)):
        # at beta=U[j]: base rows with d>U open, d==U tie; new rows with d<U open, d==U tie
        Bs.append(totb-cbo[hi[j]] + (cbt[hi[j]]-cbt[lo[j]])); Ns.append(cno[lo[j]] + (cnt[hi[j]]-cnt[lo[j]]))
        Bs.append(totb-cbo[hi[j]]); Ns.append(cno[hi[j]])
    return 100*np.array(Bs)/nbs, 100*np.array(Ns)/nns
def ausuc(B,N):
    x=B[::-1]/100; v=N[::-1]/100; return 100*np.trapezoid(v,x)
def new_at(B,N,t,tol=1e-9):
    if t<B.min()-tol or t>B.max()+tol: return np.nan
    eq=np.abs(B-t)<=tol
    if eq.any(): return N[eq].max()
    for i in range(len(B)-1):   # path order: B non-increasing
        if B[i]>t>B[i+1]:
            return N[i]+(N[i+1]-N[i])*(B[i]-t)/(B[i]-B[i+1])
    return np.nan
def brute(S,y,beta,nb=NB):
    S2=np.asarray(S,np.float64).copy(); S2[:,nb:]+=beta; return default(S2,y,nb)
def all_metrics(S,y,target):
    B,N=path(S,y); b0,n0=default(S,y)
    return dict(base0=b0,new0=n0,ausuc=ausuc(B,N),wn=wn(S,y),new_common=new_at(B,N,target))
