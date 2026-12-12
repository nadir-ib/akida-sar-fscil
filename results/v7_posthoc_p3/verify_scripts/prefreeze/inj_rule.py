import sys, numpy as np
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_posthoc_p3_common as pc
f=0; Z=pc.load_fold(f, False)
Ss=pc.saved_scores(f,'arm','F_sw',0)
for ch in (dict(lc=0.2),dict(lc=0.7),dict(lc=0.0),dict(pd=0.5),dict(mp=0.3),dict(wf=1.5)):
    r=pc.rule_run(f,dict(pc.rc.REGISTERED,**ch),0,Z)
    S=r['S'].astype(np.float16)
    print(ch,'identical' if np.array_equal(S,Ss) else 'DIFFERS', 'n_diff_entries',int((S!=Ss).sum()) if S.shape==Ss.shape else 'shape', 'Wt sha', pc.vc.sha_array(r['Wt'])[:12], 'trained', int((r['TL']>0).sum()))
