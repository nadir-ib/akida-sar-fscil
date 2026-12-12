import os,sys,json,time
os.environ.setdefault("TF_USE_LEGACY_KERAS","1"); os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
import numpy as np
from cnn2snn import load_quantized_model, convert, set_akida_version, AkidaVersion
rd=sys.argv[1]
C=json.load(open(rd+'/manifest.json'))['config']; KN=C['known']; NPC=C['npc']; W=C['num_weights']
d=np.load(rd+'/arrays.npz'); Xte=d['Xte']
with set_akida_version(AkidaVersion.v1):
    q=load_quantized_model(rd+'/model_quant.h5'); akA=convert(q)
import akida
from akida import Model, InputData, FullyConnected, AkidaUnsupervised
dev=akida.devices()[0]
akA.pop_layer()
akB=Model(); akB.add(InputData(input_shape=(1,1,512),input_bits=1,name='in'))
akB.add(FullyConnected(units=len(KN)*NPC,name='edge',activation=False))
akB.compile(optimizer=AkidaUnsupervised(num_weights=W,num_classes=len(KN),learning_competition=C['learning_competition']))
akA.map(dev,hw_only=True); akA.forward(Xte[:8])
lat=[]
for i in range(50):
    s=time.perf_counter(); akA.forward(Xte[i:i+1]); lat.append((time.perf_counter()-s)*1000)
res={'A_single_ms_resident_mean':float(np.mean(lat)),'A_single_ms_median':float(np.median(lat))}
z=np.zeros((1,1,1,512),dtype=np.uint8)
akB.map(dev,hw_only=True); akB.forward(z)
lat2=[]
for i in range(50):
    s=time.perf_counter(); akB.map(dev,hw_only=True); akB.forward(z); akA.map(dev,hw_only=True); akA.forward(Xte[i:i+1]); lat2.append((time.perf_counter()-s)*1000)
res['AB_cycle_ms_mean']=float(np.mean(lat2)); res['AB_cycle_ms_median']=float(np.median(lat2))
res['switch_overhead_ms']=res['AB_cycle_ms_mean']-res['A_single_ms_resident_mean']
# batch-amortised: full test set through A, then program B once
akA.map(dev,hw_only=True); akA.forward(Xte[:8])
s=time.perf_counter(); FA=akA.forward(Xte); tA=time.perf_counter()-s
FB=FA.reshape(len(Xte),1,1,-1)
s=time.perf_counter(); akB.map(dev,hw_only=True); akB.forward(FB); tB=time.perf_counter()-s
res['batch_A_s']=tA; res['batch_B_plus_program_s']=tB; res['n']=len(Xte)
print("JSON "+json.dumps(res))
