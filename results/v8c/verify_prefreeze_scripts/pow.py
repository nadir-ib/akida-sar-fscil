import sys, json
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp/v8c')
import v8c_power as P
P.OUT='/tmp/claude-1000/-home-umut-DEV-Radar-Classification/deec6653-3b73-477b-8374-4e8d13cc9535/scratchpad/power_rerun.json'
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): P.main()
a=json.load(open(P.OUT)); b=json.load(open('/home/umut/DEV/Radar-Classification/docs/paper/evidence/v8c/power_v8c_confirm.json'))
print('rows', len(a['rows']), 'identical json (excluding doc):', {k:v for k,v in a.items() if k!='doc'}=={k:v for k,v in b.items() if k!='doc'})
for name,r in a['rows'].items():
    x=r['by_n']['116']; g=lambda br,k: x.get(br,{}).get(k)
    if 'gate' in x['pessimistic']:
        print(f"{name[:40]:40s} mu {r['v7_mean']} sd {r['v7_fold_sd']} opt gate {g('optimistic','gate')} pess gate {g('pessimistic','gate')} pess+seed {g('pessimistic+seed','gate')} half {g('pessimistic','gate_half_margin')}")
    else:
        print(f"{name[:40]:40s} mu {r['v7_mean']} sd {r['v7_fold_sd']} opt.01 {g('optimistic','a0.01')} pess.025 {g('pessimistic','a0.025')} pess.0125 {g('pessimistic','a0.0125')} pess.01 {g('pessimistic','a0.01')} pess.00625 {g('pessimistic','a0.00625')} pess+seed.01 {g('pessimistic+seed','a0.01')} pess+seed.025 {g('pessimistic+seed','a0.025')} half.01 {g('pessimistic','half_effect_a0.01')} opt.025 {g('optimistic','a0.025')} opt.00625 {g('optimistic','a0.00625')} opt half {g('optimistic','half_effect_a0.01')} seed.0125 {g('pessimistic+seed','a0.0125')} seed.00625 {g('pessimistic+seed','a0.00625')} seedhalf {g('pessimistic+seed','half_effect_a0.01')}")
