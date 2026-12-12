"""WARN-6: §3.2'deki 1345 / 1345 / 21 / 1366 sayilarini artefakta bagla."""
import os, sys, json, glob, collections, argparse, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_sample import BASE, TEST_ELEV
ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); A=ap.parse_args()

def count(root):
    per=collections.Counter(); elev=collections.Counter(); files=[]
    for p in sorted(glob.glob(os.path.join(root,'*','*.png'))):
        cls=os.path.basename(os.path.dirname(p)); per[cls]+=1; files.append(p)
        b=os.path.basename(p)
        for tok in b.split('_'):
            if tok.isdigit() and len(tok)==3: elev[tok]+=1; break
    return per, elev, files

out={'question':'Where do the counts 1345, 1345, 21 and 1366 in Section 3.2 come from?',
     'method':('Counted directly from the working copy of the public SAMPLE release, the same '
               'tree exp/data_sample.py reads.'),
     'base':BASE, 'reps':{}}
for rep in ('qpm','decibel'):
    r={}
    for kind in ('real','synth'):
        root=os.path.join(os.path.dirname(BASE), os.path.basename(BASE), rep, kind) \
             if os.path.isdir(os.path.join(BASE,rep,kind)) else os.path.join(BASE,rep,kind)
        if not os.path.isdir(root): continue
        per,elev,files=count(root)
        r[kind]={'total':sum(per.values()),'per_class':dict(sorted(per.items())),
                 'per_elevation':dict(sorted(elev.items()))}
    if r: out['reps'][rep]=r
q=out['reps'].get('qpm',{})
out['headline']={'measured_images':q.get('real',{}).get('total'),
 'synthetic_images':q.get('synth',{}).get('total'),
 'dataset_paper_total':1366,
 'source_of_1366':('Lewis et al., Proc. SPIE 10987, 109870H (2019), Table 5, "Distribution of '
                   'publicly available SAMPLE data for each class"'),
 'shortfall':1366-(q.get('real',{}).get('total') or 0)}
out['note']=('The shortfall is recorded and does not affect the partitioning rule, which is '
             'defined by elevation and class, not by absolute counts.')
json.dump(out,open(A.out,'w'),indent=1)
h=out['headline']
print(f"olculmus {h['measured_images']} | sentetik {h['synthetic_images']} | "
      f"makale {h['dataset_paper_total']} | fark {h['shortfall']}")
