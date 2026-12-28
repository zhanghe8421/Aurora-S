import csv,json,statistics
from pathlib import Path
p=sorted((Path(__file__).resolve().parent/'results'/'v15_5b').glob('*_B1_lateral'))[-1]
r=list(csv.DictReader((p/'frames.csv').open(encoding='utf-8-sig')))
print(p.name,len(r),r[-1]['sec'])
for st in sorted({x['state'] for x in r}):print(st,sum(x['state']==st for x in r))
q=[x for x in r if x['state']=='LOCK' and x['box'] not in ('','null')]
print('locked',len(q),'span_s',q[-1]['sec'], 'range x',min(json.loads(x['box'])[0] for x in q),max(json.loads(x['box'])[0] for x in q))
for x in q[::max(1,len(q)//15)]:print(x['sec'],x['box'],x['track'],x['az_deg'],x['score'])
print('minmax z',min(float(x['track']) for x in q),max(float(x['track']) for x in q))
print('last',q[-1]['sec'],q[-1]['box'],q[-1]['track'],q[-1]['az_deg'])
