"""V7 version (22 Oct 2026) of the P4d (5 Oct 2026) — Sekil 1: islem hatti semasi (veri yok, sayi yok; yalniz yapisal etiketler).
Terimler Methods 3.2, 3.4, 3.5, 3.6, 3.7 ile birebir. Stil make_figures.py ile ayni: DejaVu Serif, pdf.fonttype 42 (Type 3 yok),
gri ton (renge bagimlilik yok), genislik 15 cm, en kucuk yazi 6.5 pt (nihai boyutta).
P5 (5 Oct 2026; yedek make_schematic.preP5.py): sekil denetimi F1-F5: (b) ozniteligi B1-ft/C-lite, spike generator = son
konvolusyon, goruntu->omurga okuna host on-isleme etiketi, lejant 'kendi kurali ve hipotezi olan ayar' (alt satir, yukseklik +0.55 cm),
ok ucu sinif-skoru yazisindan uzak, serit etiketi 'neuromorphic chip'.
V7: no 'studied' tags, B1-ft-35, chip-trained/host-scored, software twin, host heads of V7. Cikti: docs/paper/figures/v7_pipeline.{pdf,png} (300 dpi). Ortam: /home/umut/DEV/neuromorphic/venv, matplotlib 3.11.1."""
import os
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
import numpy as np
OUT = 'docs/paper/figures'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'savefig.dpi': 300,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'hatch.linewidth': 0.5})
CM = 1 / 2.54; WID, HEI, Y0 = 15.0, 9.0, -1.0          # cizim birimi = cm (eksen 0..15 x Y0..9; Y0 alti lejant satiri)
fig = plt.figure(figsize=(WID * CM, (HEI - Y0) * CM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, WID); ax.set_ylim(Y0, HEI); ax.axis('off')
FS, FT, FSM = 8, 8.5, 8                                  # govde, baslik, en kucuk

def box(x, y, w, h, fc='white', ls='-', lw=0.7, r=0.12, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec='k', lw=lw, ls=ls, zorder=z))
def txt(x, y, s, size=FS, ha='center', va='center', bold=False, color='k', z=5, **k):
    ax.text(x, y, s, fontsize=size, ha=ha, va=va, fontweight='bold' if bold else 'normal', color=color, zorder=z, linespacing=1.15, **k)
def arrow(p, q, ls='-', lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=lw, ls=ls, color='k', zorder=4,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))
def studied(x, y, w, h, s):                                # incelenen kullanici ayari: siyah zemin, beyaz yazi
    box(x, y, w, h, fc='k', r=0.08, z=6); txt(x + w / 2, y + h / 2, s, size=FSM, color='white', z=7)
def ruleF(x, y, w, h, s):                                  # rule F eklemesi: kesikli cerceve, acik gri zemin
    box(x, y, w, h, fc='0.93', ls=(0, (3, 1.5)), lw=0.8, r=0.08, z=6); txt(x + w / 2, y + h / 2, s, size=FSM, z=7)

# --- seritler: cip (ust) ve host (alt)
YM = 4.45                                                  # serit siniri
ax.add_patch(Rectangle((0.05, YM), WID - 0.1, HEI - YM - 0.05, fc='0.88', ec='none', zorder=0))
ax.add_patch(Rectangle((0.05, 0.95), WID - 0.1, YM - 0.95, fc='white', ec='0.55', lw=0.5, zorder=0))
txt(0.2, HEI - 0.25, 'neuromorphic chip', size=FT, ha='left', va='top', bold=True)
txt(0.2, YM - 0.12, 'host', size=FT, ha='left', va='top', bold=True)

# --- 1. SAR goruntusu (host) + rule F kopyalari
box(0.2, 2.3, 2.7, 1.6); txt(1.55, 3.67, 'SAR image', size=FT, bold=True)
yy, xx = np.mgrid[-1:1:48j, -1:1:48j]; rng = np.random.default_rng(0)   # yalniz sus: benek + parlak hedef lekesi (veri degil)
img = 0.25 * rng.rayleigh(1.0, (48, 48)) + np.exp(-((xx / 0.32) ** 2 + (yy / 0.18) ** 2) * 2.5)
ax.imshow(img, cmap='gray', extent=(1.1, 2.0, 2.42, 3.38), zorder=3, interpolation='nearest', vmin=0, vmax=1.3)
ruleF(0.2, 1.05, 2.7, 1.1, 'augmented arms:\nfour shifted copies\nof each new shot')

# --- 2. omurga (cip)
BX, BY, BW, BH = 3.2, 4.85, 4.15, 3.95
box(BX, BY, BW, BH); txt(BX + BW / 2, BY + BH - 0.25, 'backbone (quantised)', size=FT, bold=True)
txt(BX + BW / 2, BY + BH - 0.58, 'fine-tuned on the 35 base types', size=FS)
for i, hgt in enumerate([1.5, 1.25, 1.0, 0.75]):                     # katman yigini
    ax.add_patch(Rectangle((BX + 0.25 + i * 0.3, BY + 1.9 - hgt / 2), 0.2, hgt, fc='0.75', ec='k', lw=0.5, zorder=3))
txt(BX + 0.72, BY + 0.6, 'convolution\nlayers', size=FSM)
SGX, SGW = BX + 1.6, 2.45
ax.add_patch(Rectangle((SGX, BY + 0.2), SGW, 2.95, fc='white', ec='k', lw=1.0, zorder=3))
txt(SGX + SGW / 2, BY + 2.9, 'spike generator', size=FS, bold=True)
txt(SGX + SGW / 2, BY + 1.82, 'last convolution,\none-bit activation\nwith ceiling c:\noutput 1 if\npre-activation\nexceeds c/2', size=FSM)
arrow((BX + 1.35, BY + 1.9), (SGX, BY + 1.9), lw=0.7)
box(SGX + 0.12, BY + 0.33, SGW - 0.24, 0.45, fc='0.93', r=0.08, z=6); txt(SGX + SGW / 2, BY + 0.555, 'c set on base data', size=FSM, z=7)

# --- 3. ikili oznitelikler (host)
FX, FY, FW, FH = 4.3, 1.7, 2.85, 2.3
box(FX, FY, FW, FH); txt(FX + FW / 2, FY + FH - 0.25, 'binary features', size=FT, bold=True)
txt(FX + FW / 2, FY + FH - 0.6, 'stored on the host*', size=FS)
bits = np.random.default_rng(3).random(12) < 0.3                       # bezeme: 0/1 hucreleri
for i, b in enumerate(bits):
    ax.add_patch(Rectangle((FX + 0.32 + i * 0.185, FY + 0.95), 0.185, 0.36, fc='k' if b else 'white', ec='k', lw=0.4, zorder=3))
txt(FX + FW / 2, FY + 0.45, '2,048 bits per image,\nthe same for (a) and (b)', size=FSM)

# --- 4a. cip ustu ogrenme modeli
AX, AY, AW, AH = 7.6, 4.85, 7.2, 3.95
box(AX, AY, AW, AH); txt(AX + 0.15, AY + AH - 0.25, '(a) on-chip learning model', size=FT, bold=True, ha='left')
txt(AX + 0.15, AY + AH - 0.55, 'one-bit input layer, then the learning layer:\nfully connected, binary weights', size=FS, ha='left', va='top')
gx0, gy = AX + 0.3, AY + 1.85                                          # sinir bloklari: sinif basina NPC noron
for c, lab in enumerate(['class 1', 'class 2', 'class 40']):
    x0 = gx0 + c * 1.3 + (0.4 if c == 2 else 0)
    ax.add_patch(Rectangle((x0, gy - 0.25), 1.12, 0.5, fc='0.88', ec='k', lw=0.5, zorder=3))
    for j in range(3): ax.add_patch(Circle((x0 + 0.19 + j * 0.37, gy), 0.13, fc='white', ec='k', lw=0.6, zorder=4))
    txt(x0 + 0.56, gy - 0.45, lab, size=FSM)
txt(gx0 + 2.8, gy, '...', size=FS)
ax.annotate('', xy=(gx0, gy + 0.4), xytext=(gx0 + 1.12, gy + 0.4), arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0), zorder=4)
txt(gx0 + 0.56, gy + 0.6, 'NPC neurons', size=FSM)
txt(AX + 0.15, AY + 0.5, 'class score = maximum potential\nin its block; prediction = class\nwith the highest score', size=FSM, ha='left')
RX = AX + 4.45
box(RX, AY + 2.4, 2.6, 0.45, fc='0.93', r=0.08, z=6); txt(RX + 1.3, AY + 2.625, 'NPC 10 (F) or 1 (F1)', size=FSM, z=7)
txt(RX + 0.3, AY + 1.75, 'each neuron:\nW non-zero binary\nweights (vendor W)', size=FSM, ha='left')
box(RX, AY + 0.15, 2.6, 0.95, fc='0.93', r=0.08, z=6); txt(RX + 1.3, AY + 0.625, 'learns on the chip;\nweights read back,\nscored on the host', size=FSM, z=7)

# --- 4b. host taban cizgileri
HX, HY, HW_, HH = 7.6, 1.7, 7.2, 2.3
box(HX, HY, HW_, HH); txt(HX + 0.15, HY + HH - 0.25, '(b) host classifiers', size=FT, bold=True, ha='left')
txt(HX + 0.15, HY + HH - 0.55, 'NCM (primary comparator) and further heads;\nthe rule of (a) also runs here in software (F_sw)', size=FS, ha='left', va='top')
x0 = HX + 0.2
for s, w in (('NCM', 1.05), ('CL2N', 1.15), ('TEEN', 1.15), ('FeCAM', 1.2), ('F_sw', 1.15)):
    box(x0, HY + 0.45, w, 0.5, fc='0.88', r=0.06, z=3); txt(x0 + w / 2, HY + 0.7, s, size=FS); x0 += w + 0.2

# --- oklar
arrow((2.3, 3.9), (BX, BY + 1.9), rad=-0.2)                              # goruntu -> omurga (host -> cip)
txt(2.12, 5.55, 'resized to 224,\n3 channels (host)', size=FSM, ha='right')   # host on-isleme (extract_features_v6.py:54-59)
arrow((2.9, 1.6), (BX + 0.45, BY), ls=(0, (3, 1.5)), lw=0.8, rad=0.12)     # rule F kopyalari da omurgadan gecer
arrow((SGX + SGW / 2, BY + 0.2), (SGX + SGW / 2, FY + FH))                 # spike generator -> oznitelikler (cip -> host)
arrow((FX + FW, FY + FH - 0.4), (AX, AY + 1.35), rad=0.2)                    # oznitelikler -> (a)
arrow((FX + FW, FY + FH / 2 - 0.3), (HX, HY + HH / 2 - 0.3))               # oznitelikler -> (b)

# --- oturumlar (iki kol icin) ve lejant
SY = 0.12
box(4.3, SY, 10.5, 0.68, fc='white', lw=0.6)
txt(4.45, SY + 0.34, 'sessions, (a) and (b):', size=FS, ha='left', bold=True)
txt(7.65, SY + 0.34, 'base session\n(all base-training features)', size=FSM, ha='left')
arrow((10.85, SY + 0.34), (11.3, SY + 0.34), lw=0.7)
txt(11.4, SY + 0.34, 'incremental sessions\n(K shots per new class)', size=FSM, ha='left')
txt(0.25, Y0 + 0.5, 'grey tags: fixed settings and procedure of the protocol; SAR image: illustration, not data\ndashed: augmented arms only\n*the pre-activations of the spike generator are also stored, for the approximate continuous NCM and FeCAM references', size=FSM, ha='left')

fig.canvas.draw(); rr = fig.canvas.get_renderer(); T = [t for t in ax.texts if t.get_text().strip()]
bb = [t.get_window_extent(rr) for t in T]
for i in range(len(T)):
    for j in range(i + 1, len(T)):
        if bb[i].overlaps(bb[j]): print('UYARI metin cakismasi:', repr(T[i].get_text()), '|', repr(T[j].get_text()))
for e in ('pdf', 'png'): fig.savefig(f'{OUT}/v7_pipeline.{e}')
print('yazildi', f'{OUT}/v7_pipeline.pdf/.png')
