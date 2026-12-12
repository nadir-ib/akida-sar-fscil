import sys, os, json
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp/v8c'); sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v7_common as vc
mode=sys.argv[1]
m=json.load(open('/home/umut/DEV/Radar-Classification/runs_v8c/manifests/EOC_f0.json'))
c=m['new_types'][0]; n=m['classes'][c]['test30'][0]
p=f"{vc.DATA_ROOT}/EOC_depression/test_30/{c}/{n}"
print('path exists', os.path.exists(p))
# never actually open: replace PIL loader to detect if we got past the guard
import PIL.Image
def boom(*a,**k): raise SystemExit('GUARD PASSED: would have opened the image (not opened)')
PIL.Image.open=boom
if mode=='v8': import v8c_common as v8; v8.apply()
print('FREEZE_FILE', vc.FREEZE_FILE)
try:
    vc.load_image(p); 
except vc.FreezeError as e: print('REFUSED:', e)
