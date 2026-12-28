from data import *
from v15_16.bridge import Bridge
from collections import Counter
cv.setNumThreads(1)
for s in cohort():
 if s['key'] not in ('F04','F06','F07','F11','F08','F09'):continue
 m,sel,ts,frames,rows=load(s);t=Bridge(extended=m['extended']);t.select(*sel);print(s['key'],t.selection.get('bridge_roi'));c=Counter();lock=can=0
 for i,(g,z) in enumerate(frames):
  e=t.update(ts[i],g,z);d=t.diag
  if 'bridge_check' in d:
   c[d.get('bridge','fail')]+=1
   if not d.get('bridge') or c[d['bridge']]<=2:print(i+1,e.reason,{k:round(v,3) if isinstance(v,float) else v for k,v in d.items() if k in ['local_score','anchor_score','aspect','bridge','bridge_check','local_votes']})
  if rows[i]['phase']=='ACTION':lock+=int(e.state=='LOCK');can+=int(e.depth_m is not None)
 print(c,lock,can,flush=True)
