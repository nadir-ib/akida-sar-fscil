import sys, json, numpy as np
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_posthoc_p3_tune_host as th
import v7_posthoc_p3_common as pc
# LC 1.5 accepted?
try:
    m,st=pc.rc.build_sw(2048,40,445,40,pc.vc.seeded_init(2048,40,445,np.random.default_rng(0)),dict(lc=1.5,npc=1,wf=1.0,ip=1.0,mp=0.1,pd=0.25)); print('LC 1.5 accepted, stored', st['learning_competition'])
except Exception as e: print('LC 1.5 error', repr(e))
real=json.load
def fake(fh):
    d=real(fh)
    if 'heads' in d and 'ridge' in d.get('heads',{}): d['heads']['ridge']['pseudo_HA'][1]+=1e-9
    return d
th.json.load=fake
try:
    th.fold_job((0,['ridge'],True)); print('INJECTION NOT CAUGHT')
except RuntimeError as e: print('caught:',e)
th.json.load=real
r=th.fold_job((0,['ridge'],True)); print('clean dev',r['heads']['ridge']['repro_max_abs_diff_vs_host_tuning'])
