import sys, numpy as np, json
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp/v8c'); sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v8c_selftest as st, v8c_analysis as A, v8c_common as v8, v7_posthoc as vp
mut = len(sys.argv)>1
if mut:   # R-17 injection: tie credit of base rows ignores the new-group tie (kb instead of kb+kn)
    import inspect
    src=inspect.getsource(A.wfrontier).replace("cb_tie = np.where(okb, w / (kb + kn), 0.0)","cb_tie = np.where(okb, w / kb, 0.0)")
    assert src!=inspect.getsource(A.wfrontier); ns={}; exec(src, A.__dict__); st.wfrontier=A.wfrontier
print({k:getattr(st,k)()['PASS'] for k in ('t2','t3')})
# brute-force weighted frontier, UNEQUAL counts, ties
rng=np.random.default_rng(11); worst=0; n_pts=0
for trial in range(15):
    counts=rng.integers(3,60,40); y=np.repeat(np.arange(40),counts); rng.shuffle(y)
    S=rng.integers(0,7,(len(y),40)).astype(np.float64); w=v8.type_weights(y)
    beta,B,N=A.wfrontier(S,y,w)
    for i in range(len(beta)):
        S2=S.copy(); S2[:,35:]+=beta[i]; b,nn=A.wdefault(S2,y,w); worst=max(worst,abs(b-B[i]),abs(nn-N[i])); n_pts+=1
    # also: weighted base acc equals mean of per-type accuracies at beta=0
    cr=A.va.tie_credit(S,y); per=[cr[y==c].mean() for c in range(40)]
    b0,n0=A.wdefault(S,y,w); worst=max(worst,abs(b0-100*np.mean(per[:35])),abs(n0-100*np.mean(per[35:])))
print('unequal-count brute-force points', n_pts, 'max abs dev', worst)
