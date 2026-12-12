"""Methods v2 kanit: energy_v2 sinirlarinin yeniden hesabi (summary.json'u ureten betik kaydedilmemisti).
Girdi: docs/paper/evidence/energy_v2/s5..s9.json (exp/host_energy.py ciktilari; RAPL package-0, kart DAHIL DEGIL).
Tanimlar (her bolme s, her durum 'tam' = tum egitim kumesi, '5atis' = 5 atis):
  host_dJ      = J(YOL_A cip ustu fit) - J(YOL_B ileri+host NCM)                 [ham, bosta cikarilmamis]
  host_dJ_idle = (J_A - idle_W*T_A) - (J_B - idle_W*T_B)                           [joules_over_idle farki]
  dT           = T_A - T_B ;  dW = W_A - W_B
  bound(P)     = host_dJ - P*T_B ; T_B = YOL_B faz suresi (seconds_mean). Kart B fazinda en fazla P watt cekebilir,
                 A fazinda >=0; dolayisiyla (host+kart) A-B farki >= host_dJ - P*T_B.
  P = 2.53 W (AKD1500 veri sayfasi ray toplami, VPTX0 ve VPTX1 ayri sayilir, 2.528 W, 'pkg'),
      2.499 W (ayni toplam, VPTX bir kez sayilir; metinde 2.50 W, 'pkg_once'; 3 Ekim eklendi, Methods rev2 M7)
      ve 25 W (host'un bildirdigi PCIe yuva siniri, 'slot').
Ozet: ortalama ve t(4) %95 GA (n=5). Cikti: docs/paper/evidence/methods_v2/energy_v2_bounds.json"""
import json, numpy as np
from scipy import stats
R = '/home/umut/DEV/Radar-Classification'; E = f'{R}/docs/paper/evidence/energy_v2'
P = {'pkg': 2.53, 'pkg_once': 2.499, 'slot': 25.0}
CASES = {'tam': ('YOL_A_cip_ustu_ogrenme', 'YOL_B_tam_ileri+NCM'), '5atis': ('YOL_A_5atis_cip_ustu', 'YOL_B_5atis_ileri+NCM')}


def ci(x):
    x = np.asarray(x); h = stats.t.isf(0.025, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [round(float(x.mean()), 4), round(float(x.mean() - h), 4), round(float(x.mean() + h), 4)]


out = {'source': 'docs/paper/evidence/energy_v2/s5..s9.json', 'scope': 'RAPL package-0 only; card, DRAM, chipset excluded',
       'T_B_definition': 'seconds_mean of the YOL_B phase (on-chip forward pass + host NCM on 512-d backbone features) of the same case',
       'splits': {}, 'summary': {}}
for s in range(5, 10):
    d = json.load(open(f'{E}/s{s}.json')); ph = d['phases']; row = {'run': d['run'], 'ceil_clite': d['ceil'], 'n_train': d['n_train'],
                                                                    'idle_W': round(ph['bos_bekleme_2s']['watts_mean'], 4)}
    for k, (a, b) in CASES.items():
        A, B = ph[a], ph[b]
        r = dict(J_A=A['joules_mean'], J_B=B['joules_mean'], T_A=A['seconds_mean'], T_B=B['seconds_mean'],
                 host_dJ=A['joules_mean'] - B['joules_mean'], host_dJ_idle=A['joules_over_idle'] - B['joules_over_idle'],
                 dT_s=A['seconds_mean'] - B['seconds_mean'], dW=A['watts_mean'] - B['watts_mean'])
        for n, p in P.items(): r[f'bound_{n}'] = r['host_dJ'] - p * r['T_B']
        row[k] = {x: round(float(v), 4) for x, v in r.items()}
    out['splits'][f's{s}'] = row
for k in CASES:
    rows = [out['splits'][f's{s}'][k] for s in range(5, 10)]
    out['summary'][k] = {f: ci([r[f] for r in rows]) for f in ('host_dJ', 'host_dJ_idle', 'dT_s', 'dW', 'T_B', 'bound_pkg', 'bound_pkg_once', 'bound_slot')}
    out['summary'][k]['n_pos_host_dJ'] = int(sum(r['host_dJ'] > 0 for r in rows))
    out['summary'][k]['n_pos_bound_slot'] = int(sum(r['bound_slot'] > 0 for r in rows))
    out['summary'][k]['n_pos_bound_pkg_once'] = int(sum(r['bound_pkg_once'] > 0 for r in rows))
out['summary']['format'] = '[mean, t(4) 95% CI low, high], n=5'
out['P_watts'] = {'pkg': '2.53 (datasheet Table 25 rail sum, 2.528, VPTX0 and VPTX1 counted separately)', 'pkg_once': '2.499 (same, VPTX counted once; 2.50 W in text)', 'slot': '25.0 (host-reported PCIe slot limit)'}
# capraz kontrol: eski summary.json ile
old = json.load(open(f'{E}/summary.json'))
out['matches_existing_summary'] = all(np.allclose(old[k][f], out['summary'][k][f], atol=1e-3)
                                      for k in CASES for f in ('host_dJ', 'dT_s', 'dW', 'bound_pkg', 'bound_slot'))
out['configuration'] = ('SAMPLE V2 confirmatory splits s5..s9 (runs/20260918_*_CONF_s*), backbone = from-scratch Akida-compatible '
                        'model_quant.h5 of each run (B0-type, 4-bit), spike-generator ceiling = C-lite chosen ceiling per split '
                        '(s5 2.0, s6 2.5, s7 3.0, s8 2.5, s9 2.5), edge layer NPC=10, num_weights=30, learning_competition=0.1; '
                        'compilation/mapping outside the measurement window (exp/host_energy.py, audit MOD1). 10 repeats per phase.')
json.dump(out, open(f'{R}/docs/paper/evidence/methods_v2/energy_v2_bounds.json', 'w'), indent=1)
print(json.dumps(out['summary'], indent=1), out['matches_existing_summary'])
for s, r in out['splits'].items(): print(s, r['ceil_clite'], {k: (r['tam'][k]) for k in ('host_dJ', 'host_dJ_idle', 'T_B', 'bound_pkg', 'bound_pkg_once', 'bound_slot')})
