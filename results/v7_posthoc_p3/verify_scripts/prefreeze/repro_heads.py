import sys, json, numpy as np, time
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_posthoc_p3_common as pc
import v7_posthoc_p3_test as pt
pc.limit_threads(2)
f=0
Z=pc.load_fold(f, False, cont=True)
T=json.load(open(f'{pc.RUNS}/EOC_f{f}/host/host_tuning.json'))
fix=lambda h,v: tuple(v) if h=='teen' else float(v)
for h in ['teen','slda','fecam','ridge','logreg','fecam_cont']:
    cont=h=='fecam_cont'; ctx=pc.host_ctx(Z,f,cont); t0=time.time()
    for which in ('chosen','default'):
        v=fix(h,T['heads'][h][which]); name=h if which=='chosen' else h+'_default'
        S=pc.make_head(h,ctx,v).scores(pc.host_session(Z,f,0,cont))['test30']
        print(h,which,v,pt.repro(S,pc.saved_scores(f,'host',name,0),name), round(time.time()-t0,1))
    # fault injection
    v=fix(h,T['heads'][h]['chosen'])
    vb=(v[0]+0.1,v[1]) if h=='teen' else v*1.01
    S=pc.make_head(h,ctx,vb).scores(pc.host_session(Z,f,0,cont))['test30']
    try: pt.repro(S,pc.saved_scores(f,'host',h,0),'inj'); print(h,'INJECTION NOT CAUGHT')
    except RuntimeError as e: print(h,'injection caught:',str(e)[:160])
# ncm_cont, binproto
ctxc=pc.host_ctx(Z,f,True); ctxb=pc.host_ctx(Z,f)
print('ncm_cont',pt.repro(pc.hb.NCM(ctxc).scores(pc.host_session(Z,f,0,True))['test30'],pc.saved_scores(f,'host','ncm_cont',0),'x'))
print('binproto',pt.repro(pc.hb.BinProto(ctxb,pc.meta(f)['W_vendor']).scores(pc.host_session(Z,f,0))['test30'],pc.saved_scores(f,'host','binproto',0),'x'))
# rule
r0=pc.rule_run(f,pc.rc.REGISTERED,0,Z)
print('F_sw rep0 bit identical', np.array_equal(r0['S'].astype(np.float16), pc.saved_scores(f,'arm','F_sw',0)))
r1=pc.rule_run(f,dict(pc.rc.REGISTERED,lc=0.2),0,Z)
print('F_sw lc0.2 injection identical?', np.array_equal(r1['S'].astype(np.float16), pc.saved_scores(f,'arm','F_sw',0)))
