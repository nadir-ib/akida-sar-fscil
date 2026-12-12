import numpy as np, sys
sys.path.insert(0,'/tmp/claude-1000/-home-umut-DEV-Radar-Classification/deec6653-3b73-477b-8374-4e8d13cc9535/scratchpad/v')
from mymetrics import *
rng=np.random.default_rng(0)
y=np.repeat(np.arange(40),10)
# perfect: true class strictly highest
S=rng.random((400,40)); S[np.arange(400),y]+=5
B,N=path(S,y); print('perfect AUSUC',ausuc(B,N), 'wn',wn(S,y))
# all-constant: everything tied
S=np.zeros((400,40)); B,N=path(S,y); print('all tied AUSUC',ausuc(B,N),'default',default(S,y),'wn',wn(S,y),'expect base 1/40*100=2.5')
# brute vs vertices on random integer scores (many ties)
S=rng.integers(0,6,(400,40)).astype(float); B,N=path(S,y)
d=np.unique(S[:,:35].max(1)-S[:,35:].max(1)); ok=0;tot=0
pts=list(zip(B[1::2],N[1::2])); 
for j,u in enumerate(d):
    b,n=brute(S,y,u)
    tot+=1; ok+= np.isclose(b,B[1+2*j]) and np.isclose(n,N[1+2*j])
print('tie-vertex brute agreement',ok,'/',tot)
# between vertices
ok=0
for j in range(len(d)-1):
    b,n=brute(S,y,(d[j]+d[j+1])/2); ok+= np.isclose(b,B[2+2*j]) and np.isclose(n,N[2+2*j])
print('open-interval brute agreement',ok,'/',len(d)-1)
# inverted: true class strictly lowest among everything -> new acc 0 at all beta except? 
S=rng.random((400,40)); S[np.arange(400),y]-=5; B,N=path(S,y); print('inverted AUSUC',ausuc(B,N))
