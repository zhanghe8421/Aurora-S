"""Join observations with annotations for post-hoc scoring only, never for decisions."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,json,statistics,hashlib
import numpy as np
import evaluate
from v15_2_eval import OUT as OLD,read,HERE,Identity,Shadow,ACTIVE
from v15_2_shadow import overlap
from v15_3_evidence import Evidence

OUT=HERE/'results'/'v15_3'
POL=('guard','check','assisted','support','expanded','add_only')
KEY=('split','seq','s','target')

def save(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def key(r,extra='t'):return tuple(str(r[k]) for k in (*KEY,extra))

def load(p):
    d=json.loads(p.read_text());src=HERE/'cache'/(p.stem+'.npz')
    assert hashlib.sha256(src.read_bytes()).hexdigest()==d['signature']['cache'] and d['max_error']==0
    frames,rows,gt,links=evaluate.load(src)
    obs=d['frames'];rl=[]
    for t,o in enumerate(obs):
        for k in ['emitted','pending']:o[k]={int(i):v for i,v in o[k].items()}
        assert set(o['emitted'].values())=={r[4] for r in rows[t]}
        rl.append(evaluate.match([(*b[:4],k) for k,b in enumerate(o['det'])],gt[t]))
    return d['meta'],frames,rows,gt,links,obs,rl

def inverse(link,g):return next((i for i,j in link.items() if j==g),None)

def fate(o,k):
    if k is None:return 'none'
    if k in o['emitted']:return 'emitted'
    if k in o['pending']:return 'pending'
    return 'below_init' if o['det'][k][4]<.4 else 'not_output'

def cases(seq,first,rows,gt,links,obs,rl):
    groups=defaultdict(list)
    for a in read(OLD/'wrong_causes.csv'):
        if a['seq']==seq and int(a['source'])-int(a['t'])==first:
            groups[int(a['t']),int(a['target']),int(a['chosen'])].append(a)
    for (t,g,i),records in groups.items():
        o=obs[t];truth=gt[t][g];ds=o['det']; track=inverse(links[t],g);idx=inverse(rl[t],g)
        high,k=max(((overlap(truth,d),j) for j,d in enumerate(ds)),default=(0,None))
        if high==0:k=None
        b=idx if idx is not None else k
        tt=max((overlap(truth,r) for r in rows[t]),default=0)
        why=('identity' if track is not None else 'track_assignment' if tt>=.5 else 'no_box_at_50' if high<.5 else
             'raw_assignment' if idx is None else 'track_geometry' if idx in o['emitted'] else 'raw_only')
        prev=next(((j,inverse(links[j],g)) for j in range(t-1,-1,-1) if g in links[j].values()),(None,None))
        pt,pid=prev
        lost=removed=None
        if pid is not None:
            lost=next((first+j for j in range(pt+1,t+1) if pid in obs[j]['lost']),None)
            removed=next((first+j for j in range(pt+1,t+1) if pid in obs[j]['removed']),None)
        yield dict(seq=seq,source=t+first,target=g,chosen=i,chosen_gt=links[t][i],windows=len(records),cause=why,
            best_raw_iou=round(high,5),best_raw_idx=k,best_raw_gt=rl[t].get(k),raw_match=idx,
            raw_conf=round(ds[b][4],5) if b is not None else None,raw_fate=fate(o,b),raw_to_id=o['emitted'].get(b),
            best_track_iou=round(tt,5),target_track=track,previous_id=pid,previous_frame=pt+first if pt is not None else None,
            lost_frame=lost,removed_frame=removed,previous_now_gt=links[t].get(pid),prev_state=','.join(a['prior_lock'] for a in records))

def replay(data,old):
    meta,frames,rows,gt,links,obs,rl=data
    split='main' if meta['mode']=='next_color' else 'earlier'
    for s,seed,g in evaluate.trials((frames,rows,gt,links)):
        manager=Identity(1,s*40000000,frames[s],seed,'full');shadow=Shadow(s,frames[s],seed);probe=Evidence()
        start=None
        for t in range(s+1,s+101):
            im=frames[t];o=obs[t]
            box,state,_=manager.update(t*40000000,im,rows[t]);tid=manager.tid
            dec=shadow.step(t,im,rows[t],state,tid,tuple(manager.ranks));guard=dec['advice'].get('guard')
            z=probe.step(t,im,state,tid,shadow,dec,o['det'],o['emitted'])
            if state not in ACTIVE:
                start=None
                assert all(z[k] is None for k in ('support','check','bridge'))
            elif start is None:start=t
            def label(i,j=t):
                if i is None:return 'wait'
                if g not in gt[j]:return 'absent'
                other=links[j].get(i)
                return 'unknown' if other is None else 'ok' if other==g else 'wrong'
            raw=inverse(rl[t],g);track=inverse(links[t],g)
            r=dict(split=split,seq=meta['seq'],s=s,target=g,t=t,source=meta['first']+t,tid=tid,state=state,start=start,
                   base=label(tid if box else None),alert=int(dec['alert']),raw_alarm=int(z['alarm']),visible=int(g in gt[t]),
                   raw=raw,raw_state=fate(o,raw),track=track,**z)
            r.update(guard=guard,add_only=guard or z['bridge'],assisted=z['check'] or z['bridge'],expanded=z['check'] or z['support'])
            for k in POL:
                i=r[k];r[k+'_tag']=label(i)
                r[k+'_follow']='' if i is None else ''.join(dict(ok='O',wrong='W',unknown='?',absent='A')[label(i,j)] for j in range(t,min(s+101,t+5)))
                if i is not None:assert state in ACTIVE and i in o['emitted'].values()
            orig=old[key(r)]
            for k in ('source','tid','state','start','base','alert','guard','guard_tag','guard_follow'):
                assert orig[k]==('' if r[k] is None else str(r[k])),(key(r),k,r[k],orig[k])
            yield r

def summary(trace):
    eps={}; alarms=[];opps=[]
    for r in trace:
        if r['start'] is None:continue
        p=eps.setdefault(key(r,'start'),{k:r[k] for k in (*KEY,'start')})
        for k in POL:
            if r[k] is not None and k not in p:
                p[k]=r[k+'_tag'];p[k+'_id']=r[k];p[k+'_wait']=r['t']-r['start'];p[k+'_follow']=r[k+'_follow'];p[k+'_source']=r['source']
    for p in eps.values():
        for k in POL:
            p.setdefault(k,'skip')
            for suffix in ('_id','_wait','_follow','_source'):p.setdefault(k+suffix,None)
    prior=read(OLD/'paired_episodes.csv');assert len(eps)==len(prior)==313
    for p in prior:
        new=eps[key(p,'start')];assert new['guard']==p['guard'] and str(new['guard_id'] or '')==p['guard_id']
    save('episodes',list(eps.values()));policies=[]
    for split in ('main','earlier','all'):
        a=[p for p in eps.values() if split=='all' or p['split']==split]
        b=[r for r in trace if split=='all' or r['split']==split]
        for tag in ('ok','wrong','unknown','absent'):
            v=[r for r in b if r['state']=='LOCK' and r['base']==tag]
            alarms.append(dict(split=split,tag=tag,n=len(v),guard=sum(r['alert'] for r in v),raw=sum(r['raw_alarm'] for r in v),
                               either=sum(r['alert'] or r['raw_alarm'] for r in v),both=sum(r['alert'] and r['raw_alarm'] for r in v)))
        v=[r for r in b if r['start'] is not None and r['visible'] and r['track'] is None]
        for mode in ('none','emitted','pending','below_init','not_output'):
            part=[r for r in v if r['raw_state']==mode]
            opps.append(dict(split=split,mode=mode,n=len(part),unique=len({(r['seq'],r['source'],r['target']) for r in part}),
                              episodes=len({key(r,'start') for r in part})))
        for k in POL:
            c=Counter(p[k] for p in a);takes=[p for p in a if p[k]!='skip'];delay=[p[k+'_wait'] for p in takes]
            policies.append(dict(split=split,policy=k,episodes=len(a),issued=len(takes),coverage=round(100*len(takes)/len(a),2),
                ok=c['ok'],wrong=c['wrong'],unknown=c['unknown'],absent=c['absent'],skip=c['skip'],median_frames=statistics.median(delay) if delay else None,
                full5=sum(len(p[k+'_follow'])==5 for p in takes),ok5=sum(p[k+'_follow']=='OOOOO' for p in takes),
                wrong5=sum(p[k+'_follow']=='WWWWW' for p in takes)))
    for name,val in [('policy',policies),('alarms',alarms),('opportunities',opps)]:save(name,val);print(name,[p for p in val if p['split']=='all'])
    hidden=[];lookup={key(r):r for r in trace}
    for r in read(OLD/'hidden18.csv'):
        v=lookup[key(r)];hidden.append(dict(event=r['event'],**{k:v[k] for k in (*KEY,'source','state','base','alert','raw_alarm')}))
    assert len(hidden)==18;save('hidden18',hidden)

def main():
    old={key(r):r for r in read(OLD/'trace.csv')};trace=[];audit=[];total=0
    for p in sorted((OUT/'observations').glob('*.json')):
        d=load(p);meta=d[0];total+=sum(len(o['det']) for o in d[5]);audit.extend(cases(meta['seq'],meta['first'],*d[2:]))
        trace.extend(replay(d,old));print(p.stem,len(trace),flush=True)
    assert total==46740 and len(audit)==19 and sum(a['windows'] for a in audit)==22
    assert len(trace)==len(old)==25600 and {key(r) for r in trace}==set(old)
    save('audit19',audit);print(Counter(a['cause'] for a in audit));summary(trace);save('trace',trace)
if __name__=='__main__':main()
