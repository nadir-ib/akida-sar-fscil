"""OPTIONAL-B: §3.2'deki 252 numaralandirmasini artefakta bagla.

Metin su iddiayi tasiyor: "Enumerating all 252 possible known sets confirms that no class
takes both roles". Bu bir ARGUMANI tasidigi icin izlenebilir olmali.
"""
import sys, os, json, itertools, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from splits import SUPERCLASS

ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); A=ap.parse_args()
CLS=sorted(SUPERCLASS); K=5
roles={c:set() for c in CLS}
n=0
for known in itertools.combinations(CLS,K):
    occupied={SUPERCLASS[k] for k in known}
    n+=1
    for u in (c for c in CLS if c not in known):
        roles[u].add('far' if SUPERCLASS[u] not in occupied else 'near')
from math import comb
assert n==comb(len(CLS),K), f"numaralandirma eksik: {n} != {comb(len(CLS),K)}"
cells={}
for c in CLS: cells.setdefault(SUPERCLASS[c],[]).append(c)
both=[c for c in CLS if len(roles[c])==2]
always_far=[c for c in CLS if roles[c]=={'far'}]
res={'question':('Is the far/near label separable from vehicle identity on SAMPLE under the '
  'Table 8 super-class grid?'),
 'n_classes':len(CLS),'known_set_size':K,'n_known_sets_enumerated':n,
 'grid_cells':{str(k):v for k,v in sorted(cells.items())},
 'largest_cell':max((len(v) for v in cells.values())),
 'roles_per_class':{c:sorted(roles[c]) for c in CLS},
 'classes_taking_both_roles':both,
 'classes_always_far':always_far,
 'classes_always_near':[c for c in CLS if roles[c]=={'near'}],
 'derivation':(f"{max(len(v) for v in cells.values())} of the {len(CLS)} classes occupy one "
  f"cell, so any known set of {K} must draw at least "
  f"{max(len(v) for v in cells.values())-(len(CLS)-K)} of them; that cell is therefore always "
  "occupied and no class in it can ever be far."),
 'finding':(f"Across all {n} possible known sets, {len(both)} classes take both roles. The far "
  f"label is another name for {', '.join(always_far)}."),
 'consequence':('Semantic distance is not a manipulable variable on this dataset with this '
  'grid. Fixing the number of far unknowns per split fixes the count, not the composition.'),
 'source_of_grid':'Lewis et al., Proc. SPIE 10987, 109870H (2019), Table 8, via exp/splits.py'}
json.dump(res,open(A.out,'w'),indent=1)
print(f"{n} bilinen kumesi numaralandirildi | her iki rolu alan sinif: {len(both)} "
      f"| hep uzak: {always_far}")
