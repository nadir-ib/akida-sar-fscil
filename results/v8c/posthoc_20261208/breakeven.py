# Post hoc (8 Dec 2026): break-even rho of the V8-C Holm family, from FACTS_numbers.md item 4.2 (code copied verbatim).
# breakeven.py -- run: python3 -I breakeven.py docs/paper/evidence/v8c/results/analysis_v8c.json
import json, sys, math
def _betacf(a,b,x):
    MAXIT,EPS,FPMIN=500,3e-16,1e-300
    qab,qap,qam=a+b,a+1,a-1; c=1.0; d=1-qab*x/qap
    d=FPMIN if abs(d)<FPMIN else d; d=1/d; h=d
    for m in range(1,MAXIT+1):
        m2=2*m; aa=m*(b-m)*x/((qam+m2)*(a+m2))
        d=1+aa*d; d=FPMIN if abs(d)<FPMIN else d; c=1+aa/c; c=FPMIN if abs(c)<FPMIN else c; d=1/d; h*=d*c
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2))
        d=1+aa*d; d=FPMIN if abs(d)<FPMIN else d; c=1+aa/c; c=FPMIN if abs(c)<FPMIN else c; d=1/d; de=d*c; h*=de
        if abs(de-1)<EPS: break
    return h
def betai(a,b,x):
    if x<=0: return 0.0
    if x>=1: return 1.0
    bt=math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log(1-x))
    return bt*_betacf(a,b,x)/a if x<(a+1)/(a+b+2) else 1-bt*_betacf(b,a,1-x)/b
def tcdf(t,df):
    tail=0.5*betai(df/2,0.5,df/(df+t*t)); return tail if t<0 else 1-tail
def tppf(p,df):
    lo,hi=-100.0,100.0
    for _ in range(300):
        mid=(lo+hi)/2; lo,hi=(mid,hi) if tcdf(mid,df)<p else (lo,mid)
    return (lo+hi)/2
A=json.load(open(sys.argv[1])); n,rho0,df=8,A['rho0'],7
tc=tppf(0.975,df); fac=lambda r: math.sqrt(1/n+r/(1-r))
S={h:(A['family']['tests'][h]['mean'],
      (A['family']['tests'][h]['ci95'][1]-A['family']['tests'][h]['ci95'][0])/2/(tc*fac(rho0))) for h in ('H6','H1','H3')}
# validation against stored p values on the rho grid
dev=max(abs(tcdf(S[h][0]/(S[h][1]*fac(float(r))),df)-row[h])/row[h]
        for r,row in A['descriptive']['rho_grid'].items() for h in S)
print('max rel. deviation vs stored rho_grid:',dev)
def be(h,alpha):
    m,s=S[h]; lo,hi=0.0,0.999
    for _ in range(200):
        mid=(lo+hi)/2; lo,hi=(mid,hi) if tcdf(m/(s*fac(mid)),df)<=alpha else (lo,mid)
    return lo
order=sorted(S,key=lambda h: tcdf(S[h][0]/(S[h][1]*fac(rho0)),df))   # H1, H6, H3
for i,h in enumerate(order):
    print(h,'Holm level',0.025/(3-i),'break-even',round(be(h,0.025/(3-i)),3),'| at 0.025',round(be(h,0.025),3))
