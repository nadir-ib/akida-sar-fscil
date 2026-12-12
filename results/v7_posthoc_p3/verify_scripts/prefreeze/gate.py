import sys, os
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_posthoc_p3_common as pc
print('FREEZE_P3 exists?', os.path.exists(pc.FREEZE_P3))
Z={'Fte':0,'yte':0}
for name,fn in [('saved_scores',lambda: pc.saved_scores(0,'arm','F_sw',0)),('load_yte',lambda: pc.load_yte(0)),
                ('load_fold dry=False',lambda: pc.load_fold(0,False)),('chain_target',lambda: pc.chain_target(0,Z)),
                ('open_test_gate',lambda: pc.open_test_gate('/home/umut/DEV/Radar-Classification/exp/v7_posthoc_p3_test.py')),
                ('open_synthetic_gate (OUT real)',pc.open_synthetic_gate)]:
    try: fn(); print(name,'NOT BLOCKED')
    except Exception as e: print(name,'blocked:',type(e).__name__, str(e)[:80])
print('gate after attempts:', pc._GATE)
# positive control with a scratch freeze file
sd=os.path.dirname(os.path.abspath(__file__)); ff=f'{sd}/FAKE_FREEZE.sha256'
t='/home/umut/DEV/Radar-Classification/exp/v7_posthoc_p3_test.py'
open(ff,'w').write(f'{pc.vc.sha256_file(t)}  exp/v7_posthoc_p3_test.py\n')
pc.FREEZE_P3=ff
pc.open_test_gate(t); print('scratch freeze -> gate', pc._GATE['open'])
pc._GATE.update(open=False)
open(ff,'w').write('0'*64+'  exp/v7_posthoc_p3_test.py\n')
try: pc.open_test_gate(t); print('BAD HASH NOT CAUGHT')
except Exception as e: print('bad hash blocked:', type(e).__name__)
