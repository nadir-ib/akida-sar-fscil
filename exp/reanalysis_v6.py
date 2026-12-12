"""Aday-3 yeniden hesap betigi. YALNIZ docs/paper/evidence/** okur; cihaz cagirmaz, hicbir proje dosyasi yazmaz.
Calistir: python3 reanalysis_c3.py   (scipy gerekir; sistem python3'unde mevcut)"""
import json, glob, math, statistics as st, collections
from math import comb
from scipy import stats
E = '/home/umut/DEV/Radar-Classification/docs/paper/evidence/'
T4 = stats.t.ppf(0.975, 4)
def ci(v):
    m = st.mean(v); h = T4 * st.stdev(v) / math.sqrt(len(v))
    return round(100*m, 2), round(100*(m-h), 2), round(100*(m+h), 2), sum(x > 0 for x in v)
def power(dz, n, a=0.05):
    nc = dz*math.sqrt(n); tc = stats.t.ppf(1-a/2, n-1)
    return 1 - stats.nct.cdf(tc, n-1, nc) + stats.nct.cdf(-tc, n-1, nc)

print('== R1  C-lite: bolme-ici gurultu vs kazanc (tekrar ortalamalari, bag-rastgele test) ==')
eff = {}
for name, pat in [('SAMPLE', 'clite/s?.json'), ('ATR-EOC', 'atrnet_clite/EOC_s?.json'), ('ATR-SOC', 'atrnet_clite/SOC_s?.json')]:
    g = []
    for f in sorted(glob.glob(E + pat)):
        d = json.load(open(f)); a = d['arms']
        new = [t['tie_random_mean'] for t in a[str(d['chosen_ceil'])]['test']]
        old = [t['tie_random_mean'] for t in a[str(d['baseline_ceil'])]['test']]
        diff = st.mean(new) - st.mean(old)
        se = math.sqrt(st.variance(new)/len(new) + st.variance(old)/len(old))
        g.append(diff)
        print(f"  {f.split('evidence/')[1]:28s} kazanc {100*diff:+.2f} puan, bolme-ici SE {100*se:.2f}, z {diff/se:.2f}")
    sd = st.stdev(g); eff[name] = (100*st.mean(g), 100*sd)
    print(f"  {name}: ort {100*st.mean(g):+.2f}, bolmeler-arasi SD {100*sd:.2f}, dz {st.mean(g)/sd:.2f}, t(4) GA {ci(g)[1:3]}, n=5 guc(dz) {power(st.mean(g)/sd,5):.2f}")

print('\n== R2  Guc ve olcut alfasi ==')
for dz in (0.8, 1.0, 1.13, 1.5, 2.0):
    n = 3
    while power(dz, n) < 0.8: n += 1
    print(f"  dz {dz}: %80 guc icin n={n}; guc n=5 {power(dz,5):.2f}, n=8 {power(dz,8):.2f}, n=16 {power(dz,16):.2f}")
print(f"  P(>=4/5 | H0) = {(comb(5,4)+1)/32:.4f};  P(5/5) = {1/32:.4f};  P(>=7/8) = {(comb(8,7)+1)/256:.4f}")

print('\n== R3  C-lite rastgele-etkiler birlestirme (KESIFSEL; SAMPLE bagimli, EOC/SOC ayni siniflar) ==')
w = []; m = []; v = []
for k, (mu, sd) in eff.items():
    se2 = sd**2/5; v.append(se2); m.append(mu); w.append(1/se2)
fe = sum(a*b for a, b in zip(w, m))/sum(w); Q = sum(a*(b-fe)**2 for a, b in zip(w, m))
C = sum(w) - sum(a*a for a in w)/sum(w); tau2 = max(0, (Q-2)/C)
wr = [1/(x+tau2) for x in v]; re = sum(a*b for a, b in zip(wr, m))/sum(wr); se = math.sqrt(1/sum(wr))
print(f"  DL rastgele-etkiler: {re:+.2f} [{re-1.96*se:+.2f}, {re+1.96*se:+.2f}] puan, Q={Q:.2f}, tau2={tau2:.2f}")

print('\n== R4  NPC kurali: Acc(all) degisimi (FSCIL birincil metrigi) ==')
def g(R, m_, k): return st.mean(x[m_]['final'][k]['tie_random'] for x in R)
for S in ('EOC', 'SOC'):
    for K, npc in ((1, 1), (5, 2), (10, 5)):
        dall = []; cn = []; nov = []
        for sp in range(1, 6):
            b = [x for f in glob.glob(f'{E}atrnet_novel/{S}_s{sp}_npc10_r*.json') for x in json.load(open(f))['runs'] if x['K'] == K]
            q = [x for f in glob.glob(f'{E}atrnet_novel/{S}_s{sp}_K{K}_npc{npc}_r*.json') for x in json.load(open(f))['runs']]
            dall.append(g(q, 'chip', 'all') - g(b, 'chip', 'all')); cn.append(g(q, 'chip', 'all') - g(q, 'ncm', 'all'))
            nov.append(round(g(q, 'chip', 'novel'), 3))
        print(f"  ATR-{S} K={K:2d}: dAcc(all) kural-NPC10 {ci(dall)}; cip(kural)-NCM Acc(all) {ci(cn)}; yeni-sinif(kural) bolme 1..5 {nov} (10-yonlu sans 0.10)")
for K, npc in ((1, 1), (5, 2), (10, 5)):
    dall = []
    for sp in range(5, 10):
        b = [x for f in glob.glob(f'{E}novel/parts/s{sp}_r*.json') for x in json.load(open(f))['runs'] if x['K'] == K and x['mode'] == 'step']
        q = [x for f in glob.glob(f'{E}npc_confirm/s{sp}_K{K}_npc{npc}_r*.json') for x in json.load(open(f))['runs'] if x['mode'] == 'step']
        dall.append(g(q, 'chip', 'all') - g(b, 'chip', 'all'))
    print(f"  SAMPLE K={K:2d}: dAcc(all) kural-NPC10 {ci(dall)}")

print('\n== R5  Gelistirme bolmeleri (0/1/2): (taban+yeni)/2, NPC ile degismiyor mu? ==')
R = collections.defaultdict(list)
for f in glob.glob(E + 'exploratory_npc/s*_npc*_r*.json'):
    d = json.load(open(f))
    for r in d['runs']:
        c = r['chip']['final']; R[(r['K'], d['NPC'])].append((c['base']['tie_random'], c['novel']['tie_random']))
for k in sorted(R):
    b = st.mean(x[0] for x in R[k]); n = st.mean(x[1] for x in R[k])
    print(f"  K={k[0]} NPC={k[1]:2d}: taban {b:.3f} yeni {n:.3f} (taban+yeni)/2 {(b+n)/2:.3f} n={len(R[k])}")

print('\n== R6  ATRNet yeni-sinif gruplari (V5 EK): tek bolmeler A, cift bolmeler B ==')
print('  bolmeler 1,3,5 -> grup A; 2,4 -> grup B  => yeni-sinif genellemesi icin bagimsiz grup sayisi = 2')
