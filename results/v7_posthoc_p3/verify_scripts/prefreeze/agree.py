import sys, numpy as np
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_posthoc_p3_common as pc
for f in pc.FOLDS:
    Z=pc.load_fold(f, True, cont=True); c=float(pc.meta(f)['ceil'])
    A=pc.approx_fold(Z,c)
    print(f, c, Z['Ctr'].dtype, {k: round(float((A[k]==Z[k]).mean()),4) for k in ('Ftr','Fva','Fnp','Fnp_aug')}, 'occ approx',round(float(A['Ftr'].mean()),4),'chip',round(float(Z['Ftr'].mean()),4),'W',A['W'],pc.meta(f)['W_vendor'], pc.ceilings(f))
