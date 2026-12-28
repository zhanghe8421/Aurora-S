"""Read-only paired regression on frozen source IDs; no SDK. Run via run.ps1."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import groupby
import csv,hashlib,sys,time
import numpy as np
import cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_13 import evaluate as v
from v15_13.challenge import shifts
from v15_14.ensemble import Ensemble
from fusion import Guard
BASE=ROOT/'results/v15_12/supplement_134514'
OUT=ROOT/'results/v15_14'
OLD='V15.13';NEW='V15.14'

def write(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in rows for k in a)))
        w.writeheader();w.writerows(rows)

def check():
    hashes={r['file']:r['sha256'] for r in v.records.rows(BASE/'versions.csv')}
    for path,digest in hashes.items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    for f in ('v15_14/ensemble.py','v15_14/evaluate.py','v15_11/evaluate.py','fusion.py','v15_13/challenge.py'):
        hashes[f]=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    return hashes

def inputs():
    rows=list(v.records.rows(BASE/'sources.csv'));s,_=v.sources()
    idx={a['trial']:a for a in s}
    assert len(rows)==len({a['trial'] for a in rows})==42 and sum(int(a['n']) for a in rows)==13865
    for a in rows:
        assert all(str(idx[a['trial']][k])==j for k,j in a.items()),a
    return [idx[a['trial']] for a in rows]

class Audit(Ensemble):
    def select(self,*a):
        self.audit=[];return super().select(*a)
    def update(self,*a):
        active=self.lost is None and self.state=='LOCK'
        e=super().update(*a)
        if self.diag.get('witness'):
            assert active and e.reason=='verified' and e.depth_m and min(e.votes,e.depth_votes)>=3
        self.audit.append('assist' if self.diag.get('witness') else self.diag.get('refusal',''))
        return e

def job(arg):
    s,mode=arg;cv.setNumThreads(1);neg=s['group']=='negative'
    m,sel,ts,frames,live=v.load(s);x,y,r,b=sel[-1];cue=m['events'][1]['frame'];end=m['events'][2]['frame']
    if s['key'] in ('E01','E08'):assert [i for i,q in enumerate(live) if q['phase']=='ACTION']==list(range(cue,end))
    boxes=[('original',sel[-1])];details=[];summary=[]
    if mode=='stress':
        boxes=[(tag+str(k),(x+dx-p,y+dy-p,r+dx+p,b+dy+p)) for tag,k,dx,dy,p in shifts()]
        if s['key']=='E08':
            other=next(q for q in v.records.rows(BASE/'sources.csv') if q['key']=='E08' and q['trial']!=s['trial'])
            boxes.append(('swap',v.read(ROOT/other['path']/'trial.json')['roi']))
    for variant,box in boxes:
        models=[(OLD,v.Texture(extended=neg)),(NEW,Audit(extended=neg))]
        if mode=='ablation':models=[('coarse',Audit(fine=False)),('largest',Audit(ranked=False))]
        ref=None
        for tag,obj in models:
            meta=dict(trial=s['trial'],key=s['key'],group=s['group'],n=len(ts),variant=variant,method=tag,box=box)
            t=time.perf_counter()
            try:obj.select(*sel[:3],box)
            except ValueError as err:
                if mode!='stress':raise
                summary.append(dict(**meta,status='INVALID',error=str(err)));continue
            ms=round(1000*(time.perf_counter()-t),3)
            stats,obs=v.observe(obj,frames,ts,m['selection'],cue,s['proxy']-1,s['confirmed'],neg)
            assert len(obs)==s['n']
            if tag==OLD:ref=obs
            if ref is None:changes=None
            else:changes=sum(any(a[k]!=b[k] for k in ('box','state','reason','depth','candidate')) for a,b in zip(obs,ref))
            route=getattr(obj,'audit',['']*len(obs));assert len(route)==len(obs)
            action=obs[cue:end];seq=[a['state']=='LOCK' for a in action];locks=sum(seq)
            summary.append(dict(**meta,**stats,selected=obj.roi,witness=obj.selection.get('witness'),plans=len(getattr(obj,'plans',[])),selection_ms=ms,
                action_n=end-cue,action_lock=locks,action_can=sum(a['candidate'] is not None for a in action),gaps=sum(not k for k,g in groupby(seq)),
                total_lock=sum(a['state']=='LOCK' for a in obs),total_can=sum(a['candidate'] is not None for a in obs),changed=changes,
                assists=route.count('assist'),action_assists=route[cue:end].count('assist'),refusals=dict(Counter(a for a in route if a and a!='assist'))))
            if mode=='main':
                guard=Guard()
                for i,a in enumerate(obs):
                    zone=guard.update(a['box'],416,224,44,82)
                    assert a['state']=='LOCK' or (zone=='HOLD' and a['candidate'] is None)
                    details.append(dict(trial=s['trial'],method=tag,ts_ns=int(ts[i]),action=int(cue<=i<end),zone=zone,witness=route[i],**a))
    return summary,details

def main():
    hashes=check();sources=inputs();write('sources',sources)
    prior={r['trial']:r for r in v.records.rows(BASE/'regression.csv') if r['method']==OLD}
    jobs=sorted(sources,key=lambda a:(a['key']!='E08',-a['n']))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for mode,group in [('main',jobs),('stress',[s for s in jobs if s['key'] in ('E08','E07','E05','E06','E09')]),('ablation',[s for s in jobs if s['key']=='E08'])]:
            rows=[];details=[]
            for a,b in pool.map(job,[(s,mode) for s in group]):
                rows.extend(a);details.extend(b)
                print(mode,a[0]['trial'],[(q['method'],q['status'],q.get('action_lock'),q.get('action_can'),q.get('assists'),q.get('changed')) for q in a if q['variant']=='original' and (q.get('changed') or q['key'].startswith('E'))],flush=True)
            if mode=='main':
                assert len(details)==2*13865 and len(rows)==84
                for r in rows:
                    if r['method']==OLD:
                        for col in ['status','first','loss','ref_lock','ref_can','post_lock','post_can','after_loss_lock','after_loss_can']:
                            assert (str(r[col]) if r[col] is not None else '')==prior[r['trial']][col],(r['trial'],col)
                write('frames',details)
            assert check()==hashes;write(mode,rows)
    write('versions',[dict(file=k,sha256=h) for k,h in hashes.items()]);print('DONE',flush=True)
if __name__=='__main__':main()
