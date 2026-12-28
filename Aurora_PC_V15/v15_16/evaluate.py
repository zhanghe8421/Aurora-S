"""Causal replay using the original D7 and guard; no hardware or workbench edits."""
from data import ROOT,OUT,old,load,cohort,write,versions,cv,np,hashlib,sys,read
from v15_16.bridge import Bridge
from v15_14.ensemble import Ensemble
from v15_11.evaluate import observe
from v15_13.challenge import shifts
from fusion import Guard
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from collections import Counter

OLD='V15.14';NEW='V15.16';TARGETS=('F04','F06','F07','F11')

def hashes():
    h=versions()
    for name in ('data','bridge','evaluate'):
        path='v15_16/'+name+'.py';h[path]=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    return h

class Trace(Bridge):
    def select(self,*args):
        self.details=[];return super().select(*args)
    def update(self,*args):
        active=self.lost is None and self.state=='LOCK' and self.streak>=3
        e=super().update(*args);d=self.diag
        if d.get('bridge'):
            assert active and e.state=='LOCK' and e.reason=='verified' and e.depth_m is not None and min(e.votes,e.depth_votes)>=3
        self.details.append({f:d.get(f) for f in ['bridge','bridge_check','local_score','local_votes','anchor_score','aspect','witness','refusal']})
        return e

def job(arg):
    s,mode=arg;cv.setNumThreads(1);m,sel,ts,frames,live=load(s);neg=s['group']=='negative'
    cue=m['events'][1]['frame'];end=m['events'][2]['frame'];x,y,r,b=sel[-1]
    boxes=[('original',sel[-1])];allrows=[];detail=[]
    if mode=='stress':boxes=[(tag+str(k),(x+dx-pad,y+dy-pad,r+dx+pad,b+dy+pad)) for tag,k,dx,dy,pad in shifts()]
    for v,box in boxes:
        strategies=[(OLD,Ensemble(extended=neg)),(NEW,Trace(extended=neg))]
        if mode=='ablation':strategies=[('square',Trace(aspect=False)),('no_plane',Trace(plane_check=False))]
        base=None
        for label,tr in strategies:
            rec=dict(key=s['key'],trial=s['trial'],batch=s['batch'],group=s['group'],variant=v,method=label,n=len(ts),roi=box)
            try:tr.select(*sel[:3],box)
            except ValueError as e:
                if mode!='stress':raise
                allrows.append(dict(**rec,status='INVALID',error=str(e)));continue
            metrics,obs=observe(tr,frames,ts,m['selection'],cue,s['proxy']-1,s['confirmed'],neg)
            guard=Guard();diag=getattr(tr,'details',[{}]*len(obs));assert len(obs)==len(diag)==s['n']
            for i,(a,d) in enumerate(zip(obs,diag)):
                a.update(d);a['zone']=guard.update(a['box'],416,224,44,82)
                if a['state']!='LOCK':assert a['zone']=='HOLD' and a['candidate'] is None
                if mode=='main' and s['batch']=='F' and label==OLD:
                    assert int(live[i]['ts_ns'])==int(ts[i]) and int(live[i]['frame'])==i+1
                    for f,col in [('box','box'),('depth','z_m'),('state','state'),('reason','reason'),('candidate','candidate_mm'),('zone','zone'),('hits','hits'),('ap','votes'),('dv','depth_votes')]:
                        assert ('' if a[f] is None else str(a[f]))==live[i][OLD+'_'+col],(s['key'],i+1,f)
            if label==OLD:base=obs
            changed=sum(any(a[c]!=b[c] for c in ('state','reason','box','zone','depth','candidate')) for a,b in zip(obs,base)) if base else None
            win=obs[cue:end];mask=[q['state']=='LOCK' for q in win]
            allrows.append(dict(**rec,**metrics,focus=tr.selection.get('bridge_roi'),changed=changed,action_n=len(win),locked=sum(mask),usable=sum(q['candidate'] is not None for q in win),
                gaps=sum(not a for a,_ in groupby(mask)),depths=sum(q['depth'] is not None for q in win),bridges=sum(bool(q.get('bridge')) for q in obs),action_bridges=sum(bool(q.get('bridge')) for q in win),
                full_lock=sum(q['state']=='LOCK' for q in obs),full_can=sum(q['candidate'] is not None for q in obs),zones=dict(Counter(q['zone'] for q in win))))
            if mode=='main':detail.extend(dict(trial=s['trial'],key=s['key'],method=label,ts_ns=int(t),action=int(cue<=i<end),**a) for i,(t,a) in enumerate(zip(ts,obs)))
    return allrows,detail

if __name__=='__main__':
    digest=hashes();f=cohort();sources=f+old.inputs();write('sources',sources)
    prior={q['trial']:q for q in old.v.records.rows(ROOT/'results/v15_14/main.csv') if q['method']==OLD}
    modes=[('main',sources),('ablation',[s for s in f if s['key'] in TARGETS]),('stress',[s for s in f if s['key'] in (*TARGETS,'F08','F09')])]
    if '--main' in sys.argv:modes=modes[:1]
    if '--stress' in sys.argv:modes=modes[1:]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for mode,src in modes:
            results=[];detail=[]
            for lines,rr in pool.map(job,[(s,mode) for s in src]):
                results.extend(lines);detail.extend(rr)
                if lines[0]['batch']=='F' or lines[1].get('changed'):print(mode,lines[0]['key'],[(r['method'],r.get('locked'),r.get('usable'),r['status'],r.get('bridges'),r.get('changed')) for r in lines if r['variant']=='original'],flush=True)
            if mode=='main':
                assert len(detail)==37208 and len(results)==108
                for r in results:
                    if r['batch']!='F' and r['method']==OLD:
                        for k in ['status','after_loss_can','after_loss_lock','post_lock','post_can','ref_can','ref_lock','first','loss']:
                            assert ('' if r[k] is None else str(r[k]))==prior[r['trial']][k],(r['key'],k)
                write('frames',detail)
            assert digest==hashes();write(mode,results);print('DONE',mode,len(results),flush=True)
    write('versions',[dict(file=k,sha256=h) for k,h in digest.items()])
