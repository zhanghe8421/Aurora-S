from v15_5b_B1_capture import *
from v15_5b_B1_capture import BASE,cv,np
p=BASE/'20261223_104026_482179_B1_lateral'/'first.png';g=cv.imdecode(np.fromfile(p,np.uint8),cv.IMREAD_COLOR)
for y in range(0,224,12):
 line='';
 for x in range(0,416,5):
  b,gc,r=map(int,g[y,x]);line+='@' if r>140 and gc<110 and b<110 else '#'
 print(f'{y:03} {line}')
