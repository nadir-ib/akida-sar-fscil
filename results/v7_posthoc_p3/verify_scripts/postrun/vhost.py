import numpy as np, json, sys
from multiprocessing import Pool
sys.path.insert(0,'/tmp/claude-1000/-home-umut-DEV-Radar-Classification/deec6653-3b73-477b-8374-4e8d13cc9535/scratchpad/v')
from mymetrics import *
REPO='/home/umut/DEV/Radar-Classification'; OUT=f'{REPO}/docs/paper/evidence/v7_posthoc_p3'
SH=json.load(open(f'{OUT}/select_host.json'))
def job(a):
    task,f,rep=a
    sys.path.insert(0,f'{REPO}/exp'); import v7_posthoc_p3_common as pc; pc.limit_threads(2)
    pc.open_test_gate(f'{REPO}/exp/v7_posthoc_p3_test.py')
    head=task.rsplit('_',1)[0] if task.endswith('_sep') else task.rsplit('_ext_',1)[0]
    key='p31_au_choice' if task.endswith('_sep') else ('p34b_ha_choice' if task.endswith('_ha') else 'p34b_au_choice')
    v=SH['folds'][str(f)]['heads'][head][key]; v=tuple(v) if head=='teen' else float(v)
    d=json.load(open(f'{OUT}/runs/{task}/f{f}.json')); assert d['extra']['value']==(list(v) if head=='teen' else v)
    cont=head=='fecam_cont'; Z=pc.load_fold(f,False,cont=cont); ctx=pc.host_ctx(Z,f,cont)
    h=pc.make_head(head,ctx,v); S=h.scores(pc.host_session(Z,f,rep,cont))['test30']
    m=all_metrics(S,Z['yte'],d['chain_target'][rep]); rr=d['reps'][rep]
    return task,f,rep,{k:(round(x,6),round(rr[k],6)) for k,x in m.items()}
jobs=[('fecam_ext_ha',0,5),('teen_sep',1,3)]
if __name__=='__main__':
    with Pool(8) as p:
        for o in p.map(job,jobs): print(o)
