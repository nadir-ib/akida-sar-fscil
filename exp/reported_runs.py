"""Tur-13 denetimi: §3.8'deki sayim iddialarinin populasyonunu ARTEFAKTA bagla.

Olcut: bir kosu, bu makaleye ya da makalenin attifta bulundugu kanit dosyalarina
BIR SAYI veriyorsa raporlanmistir. Nitel olarak anilmak yetmez.
"""
import os, sys, json, glob, argparse
ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); A=ap.parse_args()
R='/home/umut/DEV/Radar-Classification'
E=os.path.join(R,'docs/paper/evidence')

groups={}
led=json.load(open(f'{E}/results_ledger.json'))
groups['confirmatory']=[v['run_dir'] for k,v in sorted(led['per_split'].items())]
det=json.load(open(f'{E}/determinism.json'))
groups['reproducibility']=[d for n,d in sorted(det['runs'].items()) if 'CONF' not in n]
sw=json.load(open(f'{E}/relu_sweep.json'))
groups['relu_sweep']=[r['run_dir'] for r in sw['rows']]

seen=[]; allruns=[]
for g,ds in groups.items():
    for d in ds:
        d=d if d.startswith('runs/') else os.path.relpath(d,R)
        if d in seen: continue
        seen.append(d); allruns.append({'run_dir':d,'role':g})

def fields(d):
    m=json.load(open(os.path.join(R,d,'manifest.json')))
    tr=tuple(sorted((m.get('training') or {})))
    return {'has_split_id': m['config'].get('split_id') is not None,
            'leak_check_fields': len(m['data'].get('leak_check') or {}),
            'closed_set_keys': sorted(m.get('closed_set') or {}),
            'training_blocks': list(tr),
            'reached_chip': bool(m.get('stage3_complete')),
            'device_readable': 'error' not in (m['environment'].get('akida_device') or {}),
            'has_val_counts': 'val' in (m['data'].get('class_counts') or {})}
for r in allruns: r.update(fields(r['run_dir']))

n=len(allruns)
# Ikinci populasyon: butunluk denetimi. Olcut FARKLI ve daha genis.
import re
integ=[]
for m in sorted(glob.glob(os.path.join(R,'runs/*/manifest.json'))):
    d=os.path.relpath(os.path.dirname(m),R)
    man=json.load(open(m))
    if not (man.get('data') or {}).get('leak_check'): continue
    mm=re.search(r'_s(\d+)$', os.path.basename(d))
    if not mm: continue
    integ.append({'run_dir':d,'split':int(mm.group(1))})
integ_splits=sorted({r['split'] for r in integ})
rep_splits=sorted({int(re.search(r'_s(\d+)$',os.path.basename(r['run_dir'])).group(1))
                   for r in allruns if re.search(r'_s(\d+)$',os.path.basename(r['run_dir']))})

n=len(allruns)
out={'populations':{
  'reported_results':{
    'criterion':('A run belongs here if it is listed as a contributing row in '
      'results_ledger.json, determinism.json or relu_sweep.json. This script does not read the '
      'manuscript; it takes the union of those three lists, dropping the confirmatory entry '
      'in determinism.json because results_ledger already carries it. Other evidence files '
      '(active_bits, dataset_inventory, distance_degeneracy) also supply numbers, but they '
      'draw on runs already in this union or on no run at all, so the union is unchanged.'),
    'n':n,
    'roles':{g:sum(1 for r in allruns if r['role']==g) for g in groups},
    'splits_covered':rep_splits},
  'partition_integrity':{
    'criterion':('A run belongs here if its manifest carries a leak_check and its directory name '
      'ends in a split identifier. This is WIDER than the reported-results population and is '
      'the population behind the claim that no integrity check reported a violation on any of '
      'the ten splits.'),
    'n':len(integ),
    'splits_covered':integ_splits,
    'runs':integ}},
 'why_two_populations':(
   f'The reported-results population covers splits {rep_splits}, not all ten. Splits 3 and 4 '
   'appear only in development runs that contribute no number to the manuscript but do carry an '
   'integrity record. Collapsing the two populations into one number would make the ten-split '
   'integrity claim rest on runs outside the declared set, so both are declared here.'),
 'n_reported':n,
 'roles':{g:sum(1 for r in allruns if r['role']==g) for g in groups},
 'excluded_but_mentioned':[{'run_dir':'runs/20260917_224510_relu6.0',
   'why_mentioned':'Section 3.3 cites it qualitatively as the one development run at ceiling 6.0.',
   'why_not_reported':('It contributes no number. It also predates the protocol: no split_id, '
     'class lists matching no split in exp/splits.json, npc and W of 100 rather than 10 and 30, '
     'an eight-field leak_check missing class_disjoint and val_azimuth_disjoint, and a closed_set '
     'with the single key float_keras. Its split_rule records no validation partition and '
     'arrays.npz carries no Xva, yet training.float reports a val_accuracy and its '
     'best_val_acc equals the single reported accuracy exactly. That accuracy times 263, the test '
     'partition size, is the whole number 248, so the validation set WAS the test partition: '
     'this is not merely similar to the setup retracted as C5, it is that setup. It is outside BOTH populations: partition_integrity excludes '
     'it by schema.')}],
 'universals_over_reported':{
   'all_have_split_id': all(r['has_split_id'] for r in allruns),
   'all_leak_check_17_fields': all(r['leak_check_fields']==17 for r in allruns),
   'all_closed_set_at_least_four_keys': all(len(r['closed_set_keys'])>=4 for r in allruns),
   'closed_set_key_counts': sorted({len(r['closed_set_keys']) for r in allruns}),
   'all_have_val_counts': all(r['has_val_counts'] for r in allruns),
   'n_reached_chip': sum(1 for r in allruns if r['reached_chip']),
   'n_device_unreadable': sum(1 for r in allruns if not r['device_readable']),
   'training_float_only': sum(1 for r in allruns if r['training_blocks']==['float']),
   'training_float_quant': sum(1 for r in allruns if r['training_blocks']==['float','quant']),
   'training_all_three': sum(1 for r in allruns if len(r['training_blocks'])==3)},
 'runs':allruns}
json.dump(out,open(A.out,'w'),indent=1)
u=out['universals_over_reported']
print(f"raporlanan: {n} (bolmeler {out['populations']['reported_results']['splits_covered']})")
print(f"butunluk  : {out['populations']['partition_integrity']['n']} (bolmeler {out['populations']['partition_integrity']['splits_covered']})")
for k,v in u.items(): print(f"  {k:28s} {v}")
