import ast, os, sys, re
R='/home/umut/DEV/Radar-Classification'
dirs=[f'{R}/exp/v8c',f'{R}/exp/v8c/board',f'{R}/exp',f'{R}/docs/paper/evidence/review_pubscope/scripts',f'{R}/docs/paper/evidence/v8c_prep/scripts']
def resolve(m):
    for d in dirs:
        p=f'{d}/{m}.py'
        if os.path.exists(p): return p
seen=set(); edges=[]
stack=[f'{R}/exp/v8c/{f}' for f in os.listdir(f'{R}/exp/v8c') if f.endswith('.py')]+[f'{R}/exp/v8c/board/{f}' for f in os.listdir(f'{R}/exp/v8c/board') if f.endswith('.py')]
# runpy targets of v8c_launch
stack+= [f'{R}/exp/{s}' for s in ('pt_finetune_v7.py','extract_continuous_v7.py','host_baselines_v7.py')]
while stack:
    p=stack.pop()
    if p in seen: continue
    seen.add(p)
    t=ast.parse(open(p).read())
    for n in ast.walk(t):
        names=[]
        if isinstance(n,ast.Import): names=[a.name.split('.')[0] for a in n.names]
        elif isinstance(n,ast.ImportFrom) and n.module: names=[n.module.split('.')[0]]
        for m in names:
            q=resolve(m)
            if q: edges.append((p,q)); stack.append(q)
for p in sorted(seen): print(os.path.relpath(p,R))
