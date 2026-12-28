"""Frozen V15.16 sources. Labels and event times are only used in scoring."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import sys,csv,hashlib,time,os
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_16 import data
from v15_17.smart import Smart,plan
from v15_11.evaluate import observe
from v15_13.challenge import shifts
from fusion import Guard
OUT=ROOT/'results/v15_17';BASE=ROOT/'results/v15_16'
TARGET=('F04','F06','F07','F11');STRESS=(*TARGET,'F08','F09')

def rows(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def write(name,values):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in values for k in r)))
        writer.writeheader();writer.writerows(values)

def digest():
    d={q['file']:q['sha256'] for q in rows(BASE/'versions.csv')}
    for path,h in d.items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h,path
    for path in ['v15_17/smart.py','v15_17/replay.py','results/v15_16/main.csv','results/v15_16/stress.csv','results/v15_16/frames.csv']:
        d[path]=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    return d

def requests(s,box):
    x,y,r,b=box;cx,cy=(x+r)//2,(y+b)//2
    yield 'box',tuple(box)
    yield 'click',(cx,cy)
    if s['batch']=='F':
        for dx in [-4,0,4]:
            for dy in [-4,0,4]:
                if dx or dy:yield 'point_%+d_%+d'%(dx,dy),(cx+dx,cy+dy)
        for tag,k,dx,dy,p in shifts():yield tag+str(k),(x+dx-p,y+dy-p,r+dx+p,b+dy+p)

class Monitored(Smart):
    def select(self,*args):
        self.traces=[];return super().select(*args)
    def update(self,*args):
        e=super().update(*args)
        self.traces.append(self.diag.get('bridge') or ('witness' if self.diag.get('witness') else ''))
        if self.model is None:assert e.box is e.depth_m is None
        elif e.reason.startswith('restored') and self.model.selection['action']!='keep':assert self.diag['competition']=='supported'
        return e

def run(s):
    cv.setNumThreads(1);m,sel,ts,frames,live=data.load(s);neg=s['group']=='negative'
    cue=m['events'][1]['frame'];end=m['events'][2]['frame'];assert cue>=30
    cache={};summ=[];details=[];plans=[]
    for tag,req in requests(s,sel[-1]):
        ident=dict(key=s['key'],trial=s['trial'],group=s['group'],batch=s['batch'],variant=tag,request=req,n=s['n'],action_n=end-cue)
        try:signature=plan(sel[1],sel[2],req)
        except ValueError as exc:
            summ.append(dict(**ident,status='INVALID',reason=str(exc)));continue
        if signature not in cache:
            tr=Monitored(extended=neg);start=time.perf_counter()
            try:tr.select(*sel[:3],req)
            except ValueError as exc:
                summ.append(dict(**ident,status='INVALID',reason=str(exc)));continue
            select_ms=round(1000*(time.perf_counter()-start),2)
            assert (tr.surface,tr.precise,tr.boxes)==signature
            metrics,obs=observe(tr,frames,ts,m['selection'],cue,s['proxy']-1,s['confirmed'],neg)
            guard=Guard();outer=Guard();assert len(obs)==s['n']
            for i,(a,route) in enumerate(zip(obs,tr.traces)):
                a.update(action=int(cue<=i<end),zone=guard.update(a['box'],416,224,44,82),assist=route,ts_ns=int(ts[i]))
                a['envelope']=tr.envelope(a['box']);a['extent_zone']=outer.update(a['envelope'],416,224,44,82)
                if a['state']!='LOCK':assert a['extent_zone']=='HOLD' and a['zone']=='HOLD' and a['candidate'] is None
            a=obs[cue:end];locked=[r['state']=='LOCK' for r in a];active=tr.model is not None
            steps=tr.steps;assert steps<=20 and steps<cue
            if not active:metrics.update(status='INVALID',reason='preview_rejected')
            else:assert all(q['candidate'] is None and not q['box'] for q in obs[:steps-1])
            code=s['trial']+'_'+tag
            for idx,q in enumerate(tr.options):
                model=q['tr'];plans.append(dict(run=code,index=idx,box=q['box'],roi=model.roi,quality=model.selection['quality'],score=q.get('rank'),preview_locks=sum(e.state=='LOCK' for e in q['measurements']),selected=int(model is tr.model)))
            rec=dict(**metrics,run=code,precise=tr.precise,center=tr.surface.center,bounds=tr.surface.bounds,depth=tr.surface.depth,selected=tr.selection.get('selected'),
                  proposal=tr.selection.get('proposal'),rank=tr.selection.get('rank17'),options=len(tr.options),steps=steps,select_ms=select_ms,wait_s=round(float((int(ts[steps-1])-int(ts[0]))/1e9),3),
                  locked=sum(locked),usable=sum(q['candidate'] is not None for q in a),gaps=sum(not k for k,_ in groupby(locked)),
                  extent_strong=sum(q['extent_zone']=='STRONG' for q in a),extent_weak=sum(q['extent_zone']=='WEAK' for q in a),
                  strong=sum(q['zone']=='STRONG' for q in a),weak=sum(q['zone']=='WEAK' for q in a))
            cache[signature]=rec
            details.extend(dict(run=code,**q) for q in obs)
        summ.append(dict(**ident,**cache[signature]))
    return summ,details,plans

if __name__=='__main__':
    v=digest();sources=data.cohort()+data.old.inputs()
    assert len(sources)==len({s['trial'] for s in sources})==54 and sum(s['n'] for s in sources)==18604
    assert all(all(str(s.get(k,""))==a for k,a in r.items()) for r,s in zip(rows(BASE/'sources.csv'),sources))
    results=[];detail=[];plans=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for records,obs,options in pool.map(run,sources):
            results.extend(records);detail.extend(obs);plans.extend(options)
            print(records[0]['key'],[(q['variant'],q.get('locked'),q['status'],q.get('reason')) for q in records[:2]],len(set(q.get('run') for q in records)),flush=True)
            if len(results)==264:write('F_progress',results)
    assert len(results)==348 and v==digest()
    write('sources',sources);write('results',results);write('frames',detail);write('options',plans);write('versions',[dict(file=k,sha256=h) for k,h in v.items()]);print('DONE',len(results),len(detail))
