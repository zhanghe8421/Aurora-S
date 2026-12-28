"""V15.9 controlled stress suite, not real camera evidence."""
from pathlib import Path
import sys
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'v15_8'))
from v15_8.stress import cases,iou
from v15_9.adaptive import tracker
OUT=ROOT/'results/v15_9'
def run(name,ts,ims,z,box):
 m=tracker();m.select(int(ts[0]),ims[0],z[0],box);out=[]
 for t,g,d in zip(ts[1:],ims[1:],z[1:]):out.append(m.update(int(t),g,d))
 return out
def main():
 rows=[]
 for name,ts,ims,z,box,gt in cases():
  out=run(name,ts,ims,z,box);wrong=right=0
  for i,e in enumerate(out,1):
   if not e.box:continue
   if gt[i] is not None and iou(e.box,gt[i])>=.6:right+=1
   else:wrong+=1
  rows.append(dict(case=name,method='V15.9',frames=len(out),correct=right,false_lock=wrong,restore_events=sum(e.reason.startswith('restored') for e in out),end=out[-1].state))
 import csv
 with (OUT/'synthetic.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for x in rows:print(x)
if __name__=='__main__':main()
