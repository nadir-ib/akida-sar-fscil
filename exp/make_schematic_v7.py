"""Figure 1: pipeline schematic (no data, no numbers other than fixed protocol settings; structural labels only).
Redrawn 11 Dec 2026 for legibility (author: "sekil 1 kalitesiz gibi"); previous version and its outputs are kept in
docs/paper/evidence/figcap_20261211/backup/. Content is that of the previous version (every label kept or merged, none
added); terms follow Methods 3.1-3.4 ("units" as defined in 3.1). Layout drawn in 14 x 9.3 units, printed at the full text
width of 16.6 cm, Liberation Serif, smallest text 7.5 pt, pdf.fonttype 42, grey scale only.
Outputs: docs/paper/figures/v7_pipeline.pdf (vector) and .png (600 dpi). Env: /home/umut/DEV/neuromorphic/venv.
"""
import os
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
import numpy as np

OUT = 'docs/paper/figures'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'pdf.fonttype': 42, 'ps.fonttype': 42})
CM = 1 / 2.54; W, H = 14.0, 9.3                      # drawing units; printed at full text width (16.6 cm)
WOUT = 16.6
YB = -0.78                                           # legend rows below the sessions bar
fig = plt.figure(figsize=(WOUT * CM, (H - YB) * WOUT / W * CM)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(YB, H); ax.axis('off')
FT, FS, FSM = 8.5, 8.0, 7.5                          # titles, body, small (pt at final size)
TAG = '0.90'                                         # grey tag fill

def box(x, y, w, h, fc='white', ls='-', lw=0.8, r=0.10, z=2, ec='k'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))

def txt(x, y, s, size=FS, ha='center', va='center', bold=False, z=5, **k):
    ax.text(x, y, s, fontsize=size, ha=ha, va=va, fontweight='bold' if bold else 'normal', zorder=z, linespacing=1.2, **k)

def tag(x, y, w, h, s, size=FSM):
    box(x, y, w, h, fc=TAG, lw=0.6, r=0.07, z=6); txt(x + w / 2, y + h / 2, s, size=size, z=7)

def arrow(p, q, ls='-', lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=lw, ls=ls, color='k', zorder=4,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))

# ---- lanes: chip (top), host (bottom)
YM = 5.05
ax.add_patch(Rectangle((0.03, YM), W - 0.06, H - YM - 0.03, fc='0.93', ec='0.6', lw=0.5, zorder=0))
ax.add_patch(Rectangle((0.03, 1.25), W - 0.06, YM - 1.25, fc='white', ec='0.6', lw=0.5, zorder=0))
txt(0.18, H - 0.2, 'neuromorphic chip', size=FT, ha='left', va='top', bold=True)
txt(0.18, YM - 0.2, 'host', size=FT, ha='left', va='top', bold=True)

# ---- SAR image (host): illustration only (speckle + bright target), smooth rendering
box(0.18, 2.95, 2.4, 1.55)
txt(1.38, 4.27, 'SAR image', size=FT, bold=True)
yy, xx = np.mgrid[-1:1:160j, -1:1:160j]; rng = np.random.default_rng(0)
img = 0.22 * rng.rayleigh(1.0, (160, 160)) + np.exp(-((xx / 0.30) ** 2 + (yy / 0.17) ** 2) * 2.5)
ax.imshow(img, cmap='gray', extent=(0.28, 1.08, 3.1, 3.95), zorder=3, interpolation='bilinear', vmin=0, vmax=1.3)
txt(1.17, 3.52, 'resized to 224,\n3 channels', size=FSM, ha='left')
box(0.18, 1.45, 2.4, 1.3, fc='0.96', ls=(0, (3, 1.5)), lw=0.8)
txt(1.38, 2.1, 'augmented arms:\nfour shifted copies\nof each new shot', size=FSM)

# ---- backbone with spike generator (chip)
BX, BY, BW, BH = 2.85, 5.3, 4.2, 3.75
box(BX, BY, BW, BH)
txt(BX + BW / 2, BY + BH - 0.25, 'backbone (quantised)', size=FT, bold=True)
txt(BX + BW / 2, BY + BH - 0.6, 'fine-tuned on the 35 base types', size=FSM)
for i, hgt in enumerate([1.35, 1.12, 0.9, 0.68]):
    ax.add_patch(Rectangle((BX + 0.2 + i * 0.27, BY + 1.75 - hgt / 2), 0.17, hgt, fc='0.72', ec='k', lw=0.5, zorder=3))
txt(BX + 0.67, BY + 0.5, 'convolution\nlayers', size=FSM)
SGX, SGY, SGW, SGH = BX + 1.5, BY + 0.15, 2.55, 2.75
box(SGX, SGY, SGW, SGH, lw=1.1, r=0.06, z=3)
txt(SGX + SGW / 2, SGY + SGH - 0.25, 'spike generator', size=FS, bold=True)
txt(SGX + SGW / 2, SGY + 1.45, 'last convolution,\none-bit activation:\noutput 1 if the\npre-activation exceeds\nhalf the ceiling', size=FSM)
tag(SGX + 0.12, SGY + 0.12, SGW - 0.24, 0.48, 'ceiling set on base data')
arrow((BX + 1.25, BY + 1.75), (SGX, BY + 1.75), lw=0.7)

# ---- binary features (host)
FX, FY, FW, FH = 4.05, 1.45, 2.95, 2.85
box(FX, FY, FW, FH)
txt(FX + FW / 2, FY + FH - 0.25, 'binary features', size=FT, bold=True)
txt(FX + FW / 2, FY + FH - 0.6, 'stored on the host*', size=FSM)
bits = np.random.default_rng(3).random(12) < 0.3
for i, b in enumerate(bits):
    ax.add_patch(Rectangle((FX + 0.37 + i * 0.185, FY + 1.3), 0.185, 0.34, fc='k' if b else 'white', ec='k', lw=0.4, zorder=3))
txt(FX + FW / 2, FY + 0.6, '2,048 bits per image,\nthe same for (a) and (b)', size=FSM)

# ---- (a) on-chip learning model
AX, AY, AW, AH = 7.3, 5.3, 6.5, 3.75
box(AX, AY, AW, AH)
txt(AX + 0.15, AY + AH - 0.25, '(a) on-chip learning model', size=FT, bold=True, ha='left')
txt(AX + 0.15, AY + AH - 0.52, 'one-bit input layer, then the learning layer:\nfully connected, binary weights', size=FSM, ha='left', va='top')
gx0, gy = AX + 0.25, AY + 1.65
for c, lab in enumerate(['class 1', 'class 2', 'class 40']):
    x0 = gx0 + c * 1.12 + (0.38 if c == 2 else 0)
    ax.add_patch(Rectangle((x0, gy - 0.22), 0.98, 0.44, fc='0.85', ec='k', lw=0.5, zorder=3))
    for j in range(3): ax.add_patch(Circle((x0 + 0.17 + j * 0.32, gy), 0.115, fc='white', ec='k', lw=0.6, zorder=4))
    txt(x0 + 0.49, gy - 0.42, lab, size=FSM)
txt(gx0 + 2.43, gy, '...', size=FS)
ax.annotate('', xy=(gx0, gy + 0.36), xytext=(gx0 + 0.98, gy + 0.36),
            arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0), zorder=4)
txt(gx0 + 0.49, gy + 0.55, 'NPC units', size=FSM)
txt(AX + 0.15, AY + 0.5, 'class score = maximum potential\nin its block; prediction = class\nwith the highest score',
    size=FSM, ha='left')
RX, RW = AX + 4.02, 2.36
tag(RX, AY + 2.08, RW, 0.4, 'NPC 10 (F) or 1 (F1)')
txt(RX + RW / 2, AY + 1.45, 'each unit: W non-zero\nbinary weights (vendor W)', size=FSM)
tag(RX, AY + 0.12, RW, 0.86, 'learns on the chip;\nweights read back,\nscored on the host')

# ---- (b) host classifiers
HX, HY, HW, HH = 7.3, 1.45, 6.5, 2.85
box(HX, HY, HW, HH)
txt(HX + 0.15, HY + HH - 0.25, '(b) host classifiers', size=FT, bold=True, ha='left')
txt(HX + 0.15, HY + HH - 0.52, 'NCM (primary comparator) and further heads;\nthe rule of (a) also runs here in software (F_sw)',
    size=FSM, ha='left', va='top')
x0 = HX + 0.22
for s in ('NCM', 'CL2N', 'TEEN', 'FeCAM', 'F_sw'):
    box(x0, HY + 0.4, 1.06, 0.5, fc='0.85', lw=0.6, r=0.06, z=3); txt(x0 + 0.53, HY + 0.56, s, size=FS, va='baseline'); x0 += 1.06 + 0.17

# ---- arrows
arrow((1.38, 4.5), (BX, BY + 1.75), rad=-0.25)                            # image -> backbone (host -> chip)
arrow((2.58, 2.1), (BX + 0.4, BY), ls=(0, (3, 1.5)), lw=0.8, rad=0.15)       # shifted copies also pass the backbone
arrow((SGX + SGW / 2, SGY), (SGX + SGW / 2, FY + FH))                       # spike generator -> features (chip -> host)
arrow((FX + FW - 0.3, FY + FH), (AX + 0.45, AY), rad=-0.25)                  # features -> (a)
arrow((FX + FW, FY + 1.1), (HX, FY + 1.1))                                   # features -> (b)

# ---- sessions (both arms) and legend
SY = 0.55
box(4.05, SY, 9.75, 0.6, lw=0.7)
txt(4.2, SY + 0.3, 'sessions, (a) and (b):', size=FS, ha='left', bold=True)
txt(6.9, SY + 0.3, 'base session\n(all base-training features)', size=FSM, ha='left')
arrow((9.85, SY + 0.3), (10.35, SY + 0.3), lw=0.7)
txt(10.45, SY + 0.3, 'incremental sessions\n(K shots per new class)', size=FSM, ha='left')
txt(0.18, 0.12, 'grey tags: fixed settings and procedure of the protocol; dashed: augmented arms only; '
    'SAR image: illustration, not data', size=FSM, ha='left', va='top')
txt(0.18, -0.3, '*the pre-activations of the spike generator are also stored, for the approximate continuous '
    'NCM and FeCAM references', size=FSM, ha='left', va='top')

# ---- overlap check (text vs text), then save
fig.canvas.draw(); rr = fig.canvas.get_renderer(); T = [t for t in ax.texts if t.get_text().strip()]
bb = [t.get_window_extent(rr) for t in T]
for i in range(len(T)):
    for j in range(i + 1, len(T)):
        if bb[i].overlaps(bb[j]): print('WARNING text overlap:', repr(T[i].get_text()), '|', repr(T[j].get_text()))
fb = fig.bbox
for t, b in zip(T, bb):
    if b.x0 < fb.x0 or b.x1 > fb.x1 or b.y0 < fb.y0 or b.y1 > fb.y1: print('WARNING text outside figure:', repr(t.get_text()))
fig.savefig(f'{OUT}/v7_pipeline.pdf'); fig.savefig(f'{OUT}/v7_pipeline.png', dpi=600)
print('written', f'{OUT}/v7_pipeline.pdf/.png')
