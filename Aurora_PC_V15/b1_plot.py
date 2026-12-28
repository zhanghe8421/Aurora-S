import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
p=sorted((Path(__file__).resolve().parent/'results'/'v15_5b').glob('*_B1_lateral'))[-1]
r=list(csv.DictReader((p/'frames.csv').open(encoding='utf-8-sig')))
t=[];xc=[];zz=[];aa=[];sc=[]
for a in r:
 if a['state']!='LOCK' or not a['box'] or a['box']=='null':continue
 x,y,u,v=json.loads(a['box']);t.append(float(a['sec']));xc.append((x+u)/2);zz.append(float(a['track'])*100);aa.append(float(a['az_deg']));sc.append(float(a['score']))
fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained')
ax[0].plot(t,xc,lw=1.4,color='#1269a8');ax[0].set_ylabel('框中心 x (px)');ax[0].grid(alpha=.25)
ax[1].plot(t,zz,lw=1.2,color='#198754',label='前向距离 Z');ax[1].set_ylabel('距离 (cm)');ax[1].set_xlabel('采集时间 (s)');ax[1].grid(alpha=.25)
fig.suptitle('Aurora S 纸盒低速横移记录（60 s，原始跟踪轨迹）')
out=p/'B1_lateral_trace.png';fig.savefig(out,dpi=160);print(out);print('n',len(t),'x',min(xc),max(xc),'z',min(zz),max(zz),'az',min(aa),max(aa),'score',min(sc),sum(sc)/len(sc))
