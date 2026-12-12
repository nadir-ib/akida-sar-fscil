import numpy as np, json, math, sys
from scipy import stats
sys.path.insert(0,'/tmp/claude-1000/-home-umut-DEV-Radar-Classification/deec6653-3b73-477b-8374-4e8d13cc9535/scratchpad/v')
from mymetrics import tie
REPO='/home/umut/DEV/Radar-Classification'; R=f'{REPO}/runs_v7'; OUT=f'{REPO}/docs/paper/evidence/v7_posthoc_p3'
P=json.load(open(f'{OUT}/p3.json'))['P3_2']
Z={f:np.load(f'{OUT}/mech/f{f}.npz') for f in range(8)}
print('npz keys',sorted(Z[0].files)[:8],'... n',len(Z[0].files))
U={f:{k[2:]:Z[f][k] for k in Z[f].files if k.startswith('u_')} for f in range(8)}
E={f:{k[2:]:Z[f][k] for k in Z[f].files if k.startswith('e_')} for f in range(8)}
Bv={f:{k[2:]:Z[f][k] for k in Z[f].files if k.startswith('b_')} for f in range(8)}
for f in range(8): assert len(U[f]['rep'])==30*5*10, len(U[f]['rep'])
print('units per fold', len(U[0]['rep']), 'events new', sum(len(E[f]['t']) for f in range(8)), 'events base', sum(len(Bv[f]['t']) for f in range(8)))
W={f:int(U[f]['W'][0]) for f in range(8)}
def fm(fn): v=[fn(U[f]) for f in range(8)]; return np.mean(v)
mine=dict(trained_per_class_sw=fm(lambda u:u['trained_sw'].sum()/150), trained_per_class_chip=fm(lambda u:u['trained_chip'].sum()/150),
 overlap_trained_sw=fm(lambda u:(u['ov_final_sw'][u['trained_sw']==1]/u['W'][0]).mean()), overlap_untrained_sw=fm(lambda u:(u['ov_final_sw'][u['trained_sw']==0]/u['W'][0]).mean()),
 overlap_init=fm(lambda u:(u['ov_init']/u['W'][0]).mean()), overlap_trained_chip=fm(lambda u:(u['ov_final_chip'][u['trained_chip']==1]/u['W'][0]).mean()),
 won_per_trained_unit=fm(lambda u:u['won'][u['trained_sw']==1].mean()), shots_per_trained_unit=fm(lambda u:u['n_shots_won'][u['trained_sw']==1].mean()),
 TL_trained_sw=fm(lambda u:u['TL_sw'][u['trained_sw']==1].mean()))
for k,v in mine.items(): print(f'{k:28s} mine {v:.6f}  p3 {P["a"][k]["mean"]:.6f}', 'OK' if abs(v-P['a'][k]['mean'])<1e-12 else 'MISMATCH')
# extra sanity on units: untrained never won? trained <=> won>0 ?
for f in range(8):
    u=U[f]; 
    a=((u['trained_sw']==1)&(u['won']==0)).sum(); b=((u['trained_sw']==0)&(u['won']>0)).sum()
    if a or b: print('fold',f,'trained but won 0:',a,'untrained but won>0:',b)
# chip vs sw trained agreement per unit
agree=np.mean(np.concatenate([U[f]['trained_sw']==U[f]['trained_chip'] for f in range(8)])); print('per-unit trained agreement sw vs chip',agree)
# cells: d_wn per (fold,new class) from saved matrices with own per-class within-new
cells=[]
for f in range(8):
    y=np.load(f'{R}/EOC_f{f}/feat/f_clite.npz')['yte']; za=np.load(f'{R}/EOC_f{f}/arms/F_sw_scores.npz'); zh=np.load(f'{R}/EOC_f{f}/host/host_aug_scores.npz')
    isn=y>=35; yn=y[isn]-35
    acc={c:dict(dwn=[],dn0=[],ntr=[],ovt=[],ovm=[],won=[]) for c in range(35,40)}
    for rep in range(30):
        Sa=za[f'r{rep}_K5_acq'].astype(np.float64); Sb=zh[f'binproto__r{rep}_K5_acq'].astype(np.float64)
        wa=tie(Sa[isn][:,35:],yn); wb=tie(Sb[isn][:,35:],yn); da=tie(Sa,y); db=tie(Sb,y)
        u=U[f]
        for c in range(35,40):
            m=(u['rep']==rep)&(u['cls']==c); tr=u['trained_sw'][m]==1
            acc[c]['dwn'].append(100*(wa[yn==c-35].mean()-wb[yn==c-35].mean())); acc[c]['dn0'].append(100*(da[y==c].mean()-db[y==c].mean()))
            acc[c]['ntr'].append(tr.sum()); acc[c]['ovt'].append((u['ov_final_sw'][m][tr]/W[f]).mean() if tr.any() else np.nan)
            acc[c]['ovm'].append((u['ov_final_sw'][m]/W[f]).max()); acc[c]['won'].append(u['won'][m][tr].mean() if tr.any() else np.nan)
    for c,v in acc.items(): cells.append(dict(fold=f,cls=c,**{k:np.nanmean(x) for k,x in v.items()}))
pc={(c['fold'],c['cls']):c for c in P['a']['cells']}
md=max(max(abs(c['dwn']-pc[(c['fold'],c['cls'])]['d_wn']),abs(c['dn0']-pc[(c['fold'],c['cls'])]['d_new0']),abs(c['ovt']-pc[(c['fold'],c['cls'])]['ov_trained'])) for c in cells)
print('cells',len(cells),'max|diff| vs p3 cells',md)
x=np.array([c['ovt'] for c in cells]); yv=np.array([c['dwn'] for c in cells]); fo=np.array([c['fold'] for c in cells])
rho=stats.spearmanr(x,yv).statistic
# own bootstrap, different seed and own resampling
g=np.random.default_rng(123456); bs=[]
for _ in range(10000):
    ks=g.integers(0,8,8); sel=np.concatenate([np.where(fo==k)[0] for k in ks])
    if np.ptp(x[sel])>0 and np.ptp(yv[sel])>0: bs.append(stats.spearmanr(x[sel],yv[sel]).statistic)
print('lead rho mine',rho,'p3',P['a']['lead_relation']['rho'],'boot CI (own seed)',np.percentile(bs,[2.5,97.5]),'p3',P['a']['lead_relation']['ci95'])
print('d_wn range over cells', yv.min(), yv.max(), 'mean', yv.mean(), '; ov_trained range', x.min(), x.max())
for k,nm in (('ntr','n_trained'),('won','won_per_trained')):
    for d,dn in (('dwn','d_wn'),('dn0','d_new0')):
        print(nm,dn,'rho mine',stats.spearmanr([c[k] for c in cells],[c[d] for c in cells]).statistic,'p3',P['a']['relation'][dn][nm]['between_types']['rho'])
# laws
IP,MP,PD=1.0,0.1,0.25
def laws(e,Wf):
    A=dict(i=math.ceil(np.float32(IP)*np.float64(1)*Wf), s=math.ceil(float(np.float32(PD))*Wf), fl=math.ceil(float(np.float32(MP))*Wf))
    Bp=dict(i=round(IP*Wf), s=round(PD*Wf), fl=round(MP*Wf))
    r={}
    r['L1']=np.mean(e['n_add']==np.minimum(e['avail'],e['SW_before']))
    for nm,p in (('L2A',A),('L2B',Bp)):
        ok=((e['k']>1)|(e['SW_before']==p['i']))&(e['SW_after']==np.maximum(p['fl'],e['SW_before']-p['s'])); r[nm]=ok.mean()
    tm=e['TL_after'].max(); r['L3']=np.mean(e['TL_after']==np.minimum(tm,e['P_before'])); r['L3alt']=np.mean(e['TL_after']==e['P_before'])
    r['L3_capbinding']=int((e['P_before']>tm).sum())
    r['L4ii']=e['is_eligible_argmax'].mean()
    return r,A,Bp
for tag,EE,key in (('new',E,'new_session'),('base',Bv,'base_session')):
    per={}
    for f in range(8):
        r,A,Bp=laws(EE[f],W[f])
        for k,v in r.items(): per.setdefault(k,[]).append(v)
        if tag=='new': print('fold',f,'W',W[f],'A',A,'B',Bp)
    for k,v in per.items():
        pk={'L1':'L1_swaps_eq_min_avail_thswap','L2A':'L2_A_ceil_float32','L2B':'L2_B_round_half_even','L3':'L3_TL_eq_min_Tmax_Pbefore','L3alt':'L3alt_TL_eq_Pbefore','L4ii':'L4ii_eligible_argmax_strict_gt'}.get(k)
        theirs=P['b'][key]['laws'][pk]['per_fold'] if pk else None
        print(tag,k,'min',round(min(v),5),'per-fold',[round(float(x),4) for x in v], '' if theirs is None else ('OK' if np.allclose(v,theirs,atol=1e-12) else 'MISMATCH'))
