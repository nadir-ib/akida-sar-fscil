import sys, numpy as np, warnings
sys.path.insert(0, '/home/umut/DEV/Radar-Classification/exp/addendum_energy'); sys.path.insert(0, '.')
import synth, ve2_analyze as v2
def show(tag, d):
    R = v2.analyse(d + '/events.jsonl', d + '/power.txt'); r = R['primary_median']
    print('##', tag, 'delta', round(r['fan']['delta_W'], 3), 'nblocks', r['fan']['n_idle_blocks_with_both'], 'thin', r['fan']['thin'])
    for w in v2.CHIP:
        x = r['result'].get(w); print('  ', w, None if x is None else (x['rounds'], round(x['dP_W']['mean'], 3), x['dP_W']['n'], round(x['frac'], 3)))
    print('   summary n:', {w: s['P_dyn_W']['n'] for w, s in r['result']['summary'].items()})
    u = R['unstratified']['result']; print('   unstrat dP:', {w: round(u[w]['dP_W']['mean'], 3) for w in v2.CHIP if w in u})
synth.make('e1', fan_in_spin=True); show('fan on during spin1 blocks', 'e1')
synth.make('e2', drop={(2, 'spin1')}); show('spin1 missing in round 2', 'e2')
synth.make('e3', spin_fan_flips=True); show('spin1 thin (fan flips every 2 s)', 'e3')
synth.make('e4', drop={(r, 'spin1') for r in range(6)}); show('spin1 missing in all rounds', 'e4')
# fan never on in idle, but on during spin1
import synth as S
src = open('synth.py').read().replace("if k % 2 == 1: fanon.append", "if False: fanon.append")
open('synth_nofanidle.py', 'w').write(src); import synth_nofanidle as S2
S2.make('e5', fan_in_spin=True); show('no fan in idle, fan on in spin1', 'e5')
