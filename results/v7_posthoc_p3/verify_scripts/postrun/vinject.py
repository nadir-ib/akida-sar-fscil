import sys, numpy as np, json, copy
REPO='/home/umut/DEV/Radar-Classification'; sys.path.insert(0,f'{REPO}/exp')
import v7_posthoc_p3_test as T, v7_posthoc_p3_common as pc, v7_posthoc_p3_analyze as A
pc.open_test_gate(f'{REPO}/exp/v7_posthoc_p3_test.py')
S=np.asarray(pc.saved_scores(0,'host','fecam',0),np.float64)
print('identical:',T.repro(S,S,'x'))
S2=S.copy(); S2[5,3]+=1e-3
try: T.repro(S2,S,'inject'); print('INJECTION NOT CAUGHT')
except RuntimeError as e: print('caught:',str(e)[:90])
# rule repro gate: non-registered config vs saved F_sw rep0
Z=pc.load_fold(0,False)
r=pc.rule_run(0,dict(pc.rc.REGISTERED,lc=0.4),0,Z)
print('perturbed cfg equals saved F_sw?', np.array_equal(r['S'].astype(np.float16),pc.saved_scores(0,'arm','F_sw',0)))
# wording table: feed synthetic intervals through analyze's classifier and table
for d1,g in (((-2,-1),(0.1,0.5)),((-1,1),(0.1,0.5)),((0.1,1),(-1,1))):
    c=(A.cls({'ci95':list(d1)}),A.cls({'ci95':list(g)})); print(d1,g,'->',c, A.P31_TABLE[c][1])
# sel-sha gate: tamper copy of a task dict
Tk={'F_sw_sep':{f:json.load(open(f'{REPO}/docs/paper/evidence/v7_posthoc_p3/runs/F_sw_sep/f{f}.json')) for f in range(8)}}
Tk['F_sw_sep'][3]['selection_sha256']['select_rule.json']='0'*64
try: A.sel_sha_check(Tk); print('SHA TAMPER NOT CAUGHT')
except AssertionError as e: print('sha tamper caught:',str(e)[:80])
