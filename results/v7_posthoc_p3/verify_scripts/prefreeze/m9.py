import sys
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_posthoc_p3_common as pc
SY=f'{pc.DRY_OUT}/synth'; pc.OUT=SY
p=f'{SY}/select_rule.json'; orig=open(p).read(); open(p,'w').write(orig+' ')
import v7_posthoc_p3_analyze as pa
try: pa.main(synthetic=True); print('M9 INJECTION NOT CAUGHT')
except AssertionError as e: print('m-9 injection caught:', str(e)[:100])
finally: open(p,'w').write(orig)
