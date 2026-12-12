import json, os, glob, numpy as np, sys
R='/home/umut/DEV/Radar-Classification'
sys.path.insert(0,R+'/exp'); import v7_common as vc
DATA=vc.DATA_ROOT
print('DATA', DATA)
cand=json.load(open(R+'/docs/paper/evidence/v8c_prep/candidate_lists.json'))['per_type']
types=sorted(cand); assert len(types)==40
# independent V7 read set: every name in every V7 manifest (all roles), JOINT, plus anything in runs_v7 *manifest* json
v7=set()
def walk(o):
    if isinstance(o,str):
        if o.endswith('.tif'): v7.add(os.path.basename(o))
    elif isinstance(o,dict):
        for v in o.values(): walk(v)
    elif isinstance(o,list):
        for v in o: walk(v)
for p in sorted(glob.glob(R+'/runs_v7/manifests/*.json')):
    walk(json.load(open(p)))
print('V7 manifest names (all roles):', len(v7), 'of which 30deg', sum('_30_' in n for n in v7))
M={f:json.load(open(f'{R}/runs_v8c/manifests/EOC_f{f}.json')) for f in range(8)}
tests={}
tot=0; mism=0; per=[]
for idx,t in enumerate(types):
    on=set(os.listdir(f'{DATA}/EOC_depression/test_30/{t}'))
    on={n for n in on if n.endswith('.tif')}
    unread=on - v7                      # independent tier
    tier={r['name'] for r in cand[t]['test30_v7_unread']}
    nd={r['name'] for r in cand[t]['test30_v7_unread'] if r['near_dup']}
    assert unread==tier, (t, len(unread), len(tier))
    el=sorted(tier-nd)
    g=np.random.default_rng([2028,30,idx]); n=min(len(el),176)
    exp=sorted(el[i] for i in g.choice(len(el),n,replace=False))
    for f in range(8):
        got=M[f]['classes'][t]['test30']
        if got!=exp: mism+=1
    tests[t]=exp; tot+=n; per.append((n,t))
    assert not set(exp)&v7 and not set(exp)&nd
print('types checked', len(types), 'fold x type mismatches', mism, 'total test', tot)
per.sort(); print('min', per[:3], 'max', per[-2:])
n=np.array([p[0] for p in per]); print('harmonic', len(n)/np.sum(1/n), 'nd total', sum(r['near_dup'] for t in types for r in cand[t]['test30_v7_unread']), 'tier total', sum(len(cand[t]['test30_v7_unread']) for t in types))
# role overlap within V8C manifests
allt=set(sum(tests.values(),[]))
for f in range(8):
    other=set()
    for c,e in M[f]['classes'].items():
        for r in ('train','val','pool'): other|=set(e.get(r,[]))
    assert not other&allt
    keys=set(k for e in M[f]['classes'].values() for k in e)
    print('fold',f,'roles',sorted(k for k in keys if k in('train','val','pool','test30','test45')), 'seed',M[f]['seed'], M[f]['ft_seeds'], 'new',M[f]['new_types'])
# shortest/longest names
L=sorted(allt,key=len); print('shortest',L[0],'longest',L[-1], 'n unique', len(allt))
# pixel sha check against V7 images
z=np.load(R+'/docs/paper/evidence/v8c_prep/universe_sha1.npz', allow_pickle=True); print(z.files)
json.dump(sorted(allt), open('/tmp/claude-1000/-home-umut-DEV-Radar-Classification/deec6653-3b73-477b-8374-4e8d13cc9535/scratchpad/v8c_test_names.json','w'))
