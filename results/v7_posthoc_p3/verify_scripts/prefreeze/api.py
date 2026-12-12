import sys, numpy as np
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_posthoc_p3_common as pc
base=dict(lc=0.1,npc=1,wf=1.0,ip=1.0,mp=0.1,pd=0.25)
for ch in (dict(pd=0.75),dict(pd=0.01),dict(ip=0.1,mp=0.0),dict(ip=0.5,mp=0.5),dict(ip=1.0,mp=0.5),dict(lc=1.0),dict(lc=0.85),dict(ip=0.25,mp=0.0),dict(lc=1.5)):
    try:
        W=445; m,st=pc.rc.build_sw(2048,40,W,40,pc.vc.seeded_init(2048,40,W,np.random.default_rng(0)),dict(base,**ch)); print(ch,'ok')
    except Exception as e: print(ch,'ERROR',repr(e)[:100])
