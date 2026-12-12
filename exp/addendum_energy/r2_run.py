"""ADDENDUM V7-R2 on the VENTUNO Q: runs the UNCHANGED exp/fscil_chip_v7.py. The only change is in this wrapper:
v7_common's RUNS/REPO point to ~/radar so the in-script chip lock file can be created on the board (the x86 paths
do not exist there). Usage: r2_run.py OUTDIR"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v7_common as vc
vc.REPO = os.path.expanduser('~/radar'); vc.RUNS = os.path.expanduser('~/radar/r2_lock')
import fscil_chip_v7
sys.exit(fscil_chip_v7.main(['data/f_clite.npz', '--arm', 'F', '--repeats', '3', '--out-dir', sys.argv[1]]))
