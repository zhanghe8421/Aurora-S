"""Verify the first D01 recording from real archived pairs. No device calls."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import sys,json,csv,itertools
import cv2 as cv
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_8.protocol import verify_archive,summarize,TAGS,save
from v15_8.bench import Trio,filter_depth
p=ROOT/'runs/20261224_164326_103694_9079380a32_V158_LIVE/D01_1038400a8b6d';out=ROOT/'results/v15_8'/p.name;out.mkdir(exist_ok=True)
m=json.loads((p/'trial.json').read_text('utf8'));assert not m['simulated'] and m['state']=='COMPLETE';rows=verify_archive(p,m);assert summarize(rows,m)==m['audit'];n=len(rows)
with np.load(p/'selection.npz') as a:trio=Trio(dict(a),m['roi'],m['selection'])
im=np.memmap(p/'frames.bgr',mode='r',dtype='u1').reshape(n,224,416,3);d=np.memmap(p/'depth.f32',mode='r',dtype='<f4').reshape(n,224,416);ts=np.fromfile(p/'ts.i64',dtype='<i8');x,y,r,b=m['roi'];core=trio.models['V15.8'].cores
print('selection',[(c.x,c.y,c.initial_z) for c in core]);mismatch=Counter();outrows=[]
for i,row in enumerate(rows):
 a=SimpleNamespace(ts=int(ts[i]),raw=im[i],preview_depth=filter_depth(d[i]),outcomes={});trio.process(a,0)
 for k in TAGS:
  for col in ('state','reason','box','z_m','candidate_mm','re_losses'):
   key=k+'_'+col;value=a.dual[key]
   if row[key]!=('' if value is None else str(value)):mismatch[key]+=1
 z=d[i,y:b,x:r];v=z[(z>=.25)&(z<=.6)];centers=[]
 for c in core:
  l=len(c.image);block=z[c.y:c.y+l,c.x:c.x+l];valid=block[(block>=.25)&(block<=.60)];centers.append(round(float(np.median(valid))*1000,1) if len(valid) else None)
 outrows.append(dict(frame=i+1,s=round(float(row['arrival_s']),3),sim=round(float(row['similarity']),4),near=round(len(v)/z.size,3),median_mm=round(float(np.median(v))*1000,1) if len(v) else None,cores_mm=centers,reference_mm=round(trio.models['V15.8'].z*1000,1),state=row['V15.8_state'],reason=row['V15.8_reason'],dv=row['V15.8_depth_votes'],box=row['V15.8_box'],candidate=row['V15.8_candidate_mm']))
with (out/'evidence.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=outrows[0]);w.writeheader();w.writerows(outrows)
print('mismatch',mismatch,'post',round((ts[-1]-ts[m['confirmation_frame']-1])/1e9,3),'rate',(n-1)*1e9/(ts[-1]-ts[0]),'gap',max(np.diff(ts))/1e6,'skip',int(rows[-1]['skipped_total'])-int(rows[0]['skipped_total']))
for k in TAGS:
 print(k,[(g[0]['frame'],g[-1]['frame'],g[0][k+'_reason']) for state,gg in itertools.groupby(rows,key=lambda q:q[k+'_state']) if state in ['LOCK','RESELECT'] and (g:=list(gg))]);print('reasons',Counter(t[k+'_reason'] for t in rows))
for lo,hi in [(1,44),(54,98),(99,380),(106,124),(380,400),(834,918)]:
 q=outrows[lo-1:hi];print(lo,hi,'sim/near/medianZ',[(k,round(float(np.median([a[k] for a in q if a[k] is not None])),4)) for k in ['sim','near','median_mm'] if any(a[k] for a in q)],'sim>=.90',sum(a['sim']>=.9 for a in q))
for i in [44,54,98,99,106,107,114,124,125,146,227,359,373,395,405,833,918]:print(outrows[i-1])
save(out/'verification.json',dict(trial=m['trial_id'],frames=n,fields=len(rows[0]),comparison_count=n*3,replay_mismatches=dict(mismatch),audit=m['audit'],post_s=(ts[-1]-ts[m['confirmation_frame']-1])/1e9))
