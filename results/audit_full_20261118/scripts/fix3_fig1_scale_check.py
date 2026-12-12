"""Editor 3 (council audit 18 Nov 2026, G-05): check that the 140-mm Figure 1 is a pure geometric scale of the 150-mm one.
Runs exp/make_schematic_v7.pre_council.py (old) and exp/make_schematic_v7.py (new) in a temp dir, re-renders the new
figure at dpi 300*15/14 so that both rasters have the same pixel grid, and reports the pixel difference. Figure 1 holds
no data; the check is on the drawing (text strings, positions, sizes).
Usage: /home/umut/DEV/neuromorphic/venv/bin/python fix3_fig1_scale_check.py"""
import os, subprocess, sys, tempfile, runpy
import numpy as np
REPO = '/home/umut/DEV/Radar-Classification'
PY = sys.executable
tmp = tempfile.mkdtemp()
for name in ('old', 'new'):
    d = os.path.join(tmp, name); os.makedirs(d)
    src = f'{REPO}/exp/make_schematic_v7.pre_council.py' if name == 'old' else f'{REPO}/exp/make_schematic_v7.py'
    subprocess.run([PY, src], cwd=d, check=True)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
# re-run the new script in-process to get the figure object, then save at the scaled dpi
d = os.path.join(tmp, 'new_hidpi'); os.makedirs(d); os.chdir(d)
g = runpy.run_path(f'{REPO}/exp/make_schematic_v7.py')
fig, ax, SC = g['fig'], g['ax'], g['SC']
fig.savefig(os.path.join(d, 'hidpi.png'), dpi=300 / SC)
old_txt = [(t.get_text(), t.get_position()) for t in runpy.run_path(f'{REPO}/exp/make_schematic_v7.pre_council.py')['ax'].texts]
new_txt = [(t.get_text(), t.get_position()) for t in ax.texts]
print('text strings and positions identical:', old_txt == new_txt, f'({len(new_txt)} texts)')
a = np.asarray(Image.open(os.path.join(tmp, 'old/docs/paper/figures/v7_pipeline.png')).convert('L'), dtype=float)
b = np.asarray(Image.open(os.path.join(d, 'hidpi.png')).convert('L'), dtype=float)
print('old px', a.shape, 'new (rescaled dpi) px', b.shape)
h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
diff = np.abs(a[:h, :w] - b[:h, :w])
print('mean abs grey diff (0-255): %.3f; share of pixels differing by >64: %.5f' % (diff.mean(), (diff > 64).mean()))
for name in ('old', 'new'):
    p = os.path.join(tmp, name, 'docs/paper/figures/v7_pipeline.pdf')
    out = subprocess.run(['pdfinfo', p], capture_output=True, text=True).stdout
    print(name, [l for l in out.splitlines() if l.startswith('Page size')][0])
    print(name, 'Type3 fonts:', subprocess.run(['pdffonts', p], capture_output=True, text=True).stdout.count('Type 3'))
