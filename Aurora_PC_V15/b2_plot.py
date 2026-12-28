import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
p=sorted((Path(__file__).resolve().parent/'results'/'v15_5b').glob('*_B2_axial'))[-1]
r=list(csv.DictReader((p/'frames.csv').open(encoding='utf-8-sig')))
t=[];z=[];az=[];scores=[];states=[];valid=[]
for a in r:
 if a['state'] not in ('LOCK','SEARCH','RESELECT'):continue
 t.append(float(a['sec']));states.append(a['state']);
 z.append(float(a['track'])*100 if a['track'] else float('nan'))
 az.append(float(a['az_deg']) if a['az_deg'] else float('nan'))
 scores.append(float(a['score']) if a['score'] else float('nan'))
fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained')
ax[0].plot(t,z,lw=1.4,color='#198754');ax[0].set_ylabel('Front distance (cm)');ax[0].grid(alpha=.25)
ax[1].plot(t,az,lw=1.2,color='#1269a8');ax[1].set_ylabel('Horizontal angle (deg)');ax[1].set_xlabel('Capture time (s)');ax[1].grid(alpha=.25)
fig.suptitle('Aurora S paper box forward-backward test (75 s)')
out=p/'B2_axial_trace.png';fig.savefig(out,dpi=160)
q=[float(a['track']) for a in r if a['state']=='LOCK' and a['track']]
print(p.name,len(r),'lock',sum(a['state']=='LOCK' for a in r),'search',sum(a['state']=='SEARCH' for a in r),'reselect',sum(a['state']=='RESELECT' for a in r),'valid depth',len(q),'z cm',min(q)*100,max(q)*100,'angle',min(float(a['az_deg']) for a in r if a['az_deg']),max(float(a['az_deg']) for a in r if a['az_deg']),'chart',out)
