# Independent recomputation of P3 fold statistics from runs/*/f*.json (own NB-corrected CI).
import json, glob, os, math, sys
import numpy as np
from scipy import stats
OUT='/home/umut/DEV/Radar-Classification/docs/paper/evidence/v7_posthoc_p3'
P=json.load(open(f'{OUT}/p3.json'))
def load(t):
    return {f: json.load(open(f'{OUT}/runs/{t}/f{f}.json')) for f in range(8)}
T={os.path.basename(p): load(os.path.basename(p)) for p in glob.glob(f'{OUT}/runs/*') if os.path.isdir(p)}
def A(t,m,sub=None):
    return np.array([[ (r[sub] if sub else r)[m] for r in T[t][f]['reps']] for f in range(8)],float)
TC=stats.t.ppf(0.975,7); FAC=1/8+0.125/0.875
def nb(a,b=None):
    d=a-(b if b is not None else 0)
    nan=int(np.isnan(d).sum())
    fv=np.array([np.nanmean(r) for r in d])
    m=fv.mean(); se=fv.std(ddof=1)*math.sqrt(FAC)
    return dict(mean=m,lo=m-TC*se,hi=m+TC*se,neg=int((fv<0).sum()),pos=int((fv>0).sum()),nan=nan,fv=fv)
def cmp(name,mine,theirs,tol=1e-9):
    ok = abs(mine['mean']-theirs['mean'])<tol and abs(mine['lo']-theirs['ci95'][0])<tol and abs(mine['hi']-theirs['ci95'][1])<tol and mine['neg']==theirs['n_neg']
    print(f"{'OK ' if ok else 'MISMATCH'} {name:60s} {mine['mean']:+.3f} ({mine['lo']:+.3f},{mine['hi']:+.3f}) neg {mine['neg']}/8 nanreps {mine['nan']} | p3: {theirs['mean']:+.3f} ({theirs['ci95'][0]:+.3f},{theirs['ci95'][1]:+.3f}) {theirs['n_neg']}")
    return ok
n=0; bad=0
def C(name, mine, theirs):
    global n,bad; n+=1; bad+= not cmp(name,mine,theirs)
P1=P['P3_1']
for arm,bp in (('F_sw_sep','binproto_Wsep'),('F_sw_wn','binproto_Wwn')):
    for m in ('ausuc','new_common','wn'):
        C(f'{arm}-{bp} {m}', nb(A(arm,m),A(bp,m)), P1[arm]['vs_binproto_sameW'][m])
        C(f'{arm}-ref_binproto {m}', nb(A(arm,m),A('ref_binproto',m)), P1[arm]['vs_binproto_Wvendor'][m])
        C(f'{arm}-ref_ncm {m}', nb(A(arm,m),A('ref_ncm',m)), P1[arm]['vs_ncm'][m])
        C(f'{arm}-ref_F_sw {m}', nb(A(arm,m),A('ref_F_sw',m)), P1[arm]['vs_F_sw'][m])
    for m in ('new0','base0','ha0'):
        C(f'{arm}-ref_ncm default {m}', nb(A(arm,m),A('ref_ncm',m)), P1[arm]['default_vs_ncm'][m])
C('PRIMARY Delta1', nb(A('F_sw_sep','ausuc'),A('binproto_Wsep','ausuc')), P1['primary']['Delta1'])
C('PRIMARY G', nb(A('F_sw_sep','ausuc'),A('ref_F_sw','ausuc')), P1['primary']['G'])
reg=nb(A('ref_F_sw','ausuc'),A('ref_binproto','ausuc'))['mean']; d1=nb(A('F_sw_sep','ausuc'),A('binproto_Wsep','ausuc'))['mean']
d1v=nb(A('F_sw_sep','ausuc'),A('ref_binproto','ausuc'))['mean']
print('closure', (d1-reg)/(-reg), P1['closure_fraction_ausuc']['fraction'], 'Wvendor', (d1v-reg)/(-reg), P1['closure_fraction_ausuc']['fraction_Wvendor_prototype'], 'reg gap',reg)
for h in ['teen','slda','fecam','ridge','logreg','fecam_cont']:
    H=P1['host_heads'][h]; t=f'{h}_sep'
    for m in ('ausuc','new0','ha0'): C(f'{t}-ref_{h} {m}', nb(A(t,m),A(f'ref_{h}',m)), H['minus_v7_tuned'][m])
    C(f'{t}-ncm ausuc', nb(A(t,'ausuc'),A('ref_ncm','ausuc')), H['minus_ncm']['ausuc'])
    for m in ('ausuc','new_common'):
        C(f'F_sw_sep-{t} {m}', nb(A('F_sw_sep',m),A(t,m)), H['F_sw_sep_minus_head'][m])
        C(f'chipF-{t} {m}', nb(A('ref_F',m),A(t,m)), H['chip_minus_head'][m])
        sym=f'{h}_ext_au' if h!='teen' else 'teen_sep'
        assert H['search_symmetric']['head_task']==sym, (h,H['search_symmetric']['head_task'])
        C(f'SEARCHSYM F_sw_sep-{sym} {m}', nb(A('F_sw_sep',m),A(sym,m)), H['search_symmetric']['F_sw_sep_minus_head'][m])
for t in ('F_sw_ep2','F_sw_ep3','F_sw_ep5','F_sw_ep10','F_sw_npc5','F_sw_npc25'):
    for m in ('ausuc','new_common','wn'):
        C(f'{t}-binproto {m}', nb(A(t,m),A('ref_binproto',m)), P['P3_2']['c'][t]['vs_binproto'][m])
        C(f'{t}-F_sw {m}', nb(A(t,m),A('ref_F_sw',m)), P['P3_2']['c'][t]['vs_F_sw'][m])
    vb=nb(A(t,'ausuc'),A('ref_binproto','ausuc'))['mean']; print(t,'share',(vb-reg)/(-reg), P['P3_2']['c'][t]['gap_share_closed'])
for role in ('lo','c','hi','chip'):
    t=f'ap_{role}'; Q=P['P3_4a'][role]
    for key,(a,b) in dict(binarisation_ncm_minus_ncm_cont=('ncm','ncm_cont'),binproto_minus_ncm=('binproto','ncm'),F_sw_minus_binproto=('F_sw','binproto'),F_sw_minus_ncm=('F_sw','ncm')).items():
        for m in ('ausuc','new_common','wn'):
            C(f'{t} {key} {m}', nb(A(t,m,a),A(t,m,b)), Q[key][m])
for n_ in ('ncm','binproto','F_sw'):
    C(f'approx c-chip {n_}', nb(A('ap_c','ausuc',n_),A('ap_chip','ausuc',n_)), P['P3_4a']['approximation_c_minus_chip'][n_])
for h in ['fecam','fecam_cont','slda','ridge','logreg']:
    for c in ('ha','au'):
        t=f'{h}_ext_{c}'; Q=P['P3_4b'][h][c]
        for m in ('ausuc','new0','ha0','new_common'): C(f'{t}-ref_{h} {m}', nb(A(t,m),A(f'ref_{h}',m)), Q['minus_v7_tuned'][m])
        for m in ('ausuc','new0'): C(f'{t}-ncm {m}', nb(A(t,m),A('ref_ncm',m)), Q['minus_ncm'][m])
        for m in ('ausuc','new_common'): C(f'chipF-{t} {m}', nb(A('ref_F',m),A(t,m)), Q['chip_minus_head'][m])
print('compared',n,'mismatches',bad)
# NaN repeat accounting
tot=0
for t in T:
    for f in range(8):
        for r in T[t][f]['reps']:
            for k,v in r.items():
                if isinstance(v,dict):
                    for kk,vv in v.items():
                        if isinstance(vv,float) and math.isnan(vv): tot+=1; print('NaN',t,f,r['rep'],k,kk)
                elif isinstance(v,float) and math.isnan(v): tot+=1; print('NaN',t,f,r['rep'],k)
print('NaN readouts total',tot)
