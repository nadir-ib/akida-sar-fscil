import sys, json
sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp/v8c'); sys.path.insert(0,'/home/umut/DEV/Radar-Classification/exp')
import v8c_common as v8
v8.cfg()['dry']['folds']=list(range(int(sys.argv[2])))
import v8c_analysis as A
D=sys.argv[1]
A.main(['--dry','--root',D,'--out',D+f'/analysis_{sys.argv[2]}f.json'])
j=json.load(open(D+f'/analysis_{sys.argv[2]}f.json')); print(j['status'], j['n_folds'], {h:(round(v['p_one_sided'],4),v['holm_rejected']) for h,v in j['family']['tests'].items()}, list(j['family']['tests']))
