import os,json,sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
import numpy as np, akida
from akida import Model, InputData, FullyConnected, AkidaUnsupervised
dev=akida.devices()[0]
for nchan in (512,2048):
  for units in (50,100):
    for W in (15,30,120,350,700):
      try:
        m=Model(); m.add(InputData(input_shape=(1,1,nchan),input_bits=1,name='in'))
        m.add(FullyConnected(units=units,name='edge',activation=False))
        m.compile(optimizer=AkidaUnsupervised(num_weights=W,num_classes=5,learning_competition=0.1))
        m.map(dev,hw_only=True)
        cc={str(k).split('.')[-1]:v for k,v in m.component_count.items()}
        r=f"OK {cc}"
      except Exception as e:
        r="FAIL "+str(e).split('\n')[0][:120]
      print(f"chan={nchan} units={units} W={W}: {r}")
