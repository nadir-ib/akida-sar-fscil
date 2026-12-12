import sys, numpy as np
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_posthoc_p3_common as pc
import v7_posthoc_p3_test as pt
pc._GATE.update(open=True, how='verifier: V7 reproduction only')
pc.limit_threads(2); f=0
Z=pc.load_fold(f, False, cont=True)
Zc=dict(Z, W=int(pc.meta(f)['W_vendor'])); cb=pc.host_ctx(Zc,f); sb0=pc.host_session(Zc,f,0)
print('ncm', pt.repro(pc.hb.NCM(cb).scores(sb0)['test30'], pc.saved_scores(f,'host','ncm',0),'x'))
print('binproto', pt.repro(pc.hb.BinProto(cb,Zc['W']).scores(sb0)['test30'], pc.saved_scores(f,'host','binproto',0),'x'))
S=pc.rule_run(f,pc.rc.REGISTERED,0,Zc,W=Zc['W'])['S'].astype(np.float16); print('F_sw ap path identical', np.array_equal(S,pc.saved_scores(f,'arm','F_sw',0)))
# injection: approx bits at registered ceiling should NOT reproduce chip-bit binproto
A=pc.approx_fold(Z, float(pc.meta(f)['ceil'])); ca=pc.host_ctx(A,f)
try: pt.repro(pc.hb.BinProto(ca,A['W']).scores(pc.host_session(A,f,0))['test30'], pc.saved_scores(f,'host','binproto',0),'inj'); print('INJ NOT CAUGHT')
except RuntimeError as e: print('injection caught', str(e)[:90])
