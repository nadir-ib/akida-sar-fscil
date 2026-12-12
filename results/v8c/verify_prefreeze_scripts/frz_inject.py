import sys, subprocess
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp/v8c'); sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v8c_freeze as F
target=sys.argv[1]
orig=F.vc.sha256_file
F.vc.sha256_file=lambda p,n=None: ('0'*64 if p.endswith(target) else orig(p,n))
sys.exit(F.main(['--check-only']))
