"""Read-only paired replay. GT is used for trial selection and post-hoc scoring only."""
from collections import Counter
import csv,json,statistics
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import evaluate
from identity_manager import Identity
from v15_2_shadow import Shadow,ACTIVE,MODES,POLICIES

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'/'v15_2'
OLD=HERE/'results'/'v15_1'


def save(name,data):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def checks():
    rng=np.random.default_rng(42); im=rng.integers(0,255,(80,80),dtype=np.uint8)
    a=(5,5,25,25,1,.9); b=(50,50,70,70,2,.9)
    x=Shadow(0,im,a); initial=x.frozen
    for t in range(1,4):
        ans=x.step(t,im,[a,b],'SEARCH',1,[(1,.1)])
        assert ('guard' in ans['advice'])==(t==3)
        assert x.frozen is initial and x.anchor==0
    assert not x.step(4,im,[b],'SEARCH',1,[])['advice']
    assert not x.step(5,im,[a],'SEARCH',1,[])['advice'].get('guard')
    assert not x.step(6,im,[a],'RESELECT',1,[])['rank'] and not x.hist
    assert not x.step(7,im,[a],'SEARCH',1,[(1,.1)])['advice']
    x=Shadow(0,im,a)
    for t in range(1,6):
        assert not x.step(t,im,[a,(*a[:4],2,.7)],'SEARCH',1,[(1,.1),(2,.12)])['advice'].get('guard')
    assert not x.step(6,im,[a],'PREDICT',1,[])['advice']
    assert not x.step(7,im,[a],'SEARCH',1,[(1,.1)])['advice']
    assert not x.step(9,im,[a],'SEARCH',1,[(1,.1)])['advice']


def replay(file,split):
    frames,rows,gt,links=evaluate.load(file)
    with np.load(file) as d: meta=json.loads(str(d['meta']))
    assert meta['fps']==25 and len(frames)==200
    for s,seed,target in evaluate.trials((frames,rows,gt,links)):
        m=Identity(1,s*40000000,frames[s],seed,'full')
        ref=Identity(1,s*40000000,frames[s],seed,'full')
        model=Shadow(s,frames[s],seed)
        start=None
        for t in range(s+1,s+101):
            args=(t*40000000,frames[t],rows[t]); baseline=ref.update(*args)
            out=m.update(*args);box,state,_=out
            begin=perf_counter_ns()
            z=model.step(t,frames[t],rows[t],state,m.tid,tuple(m.ranks))
            ms=(perf_counter_ns()-begin)/1e6
            assert baseline==out and (ref.tid,ref.reason,ref.ranks)==(m.tid,m.reason,m.ranks)
            active=state in ACTIVE
            if not active: start=None
            elif start is None:start=t
            if state=='RESELECT':assert not z['rank'] and not z['advice'] and not model.hist
            def label(i,j=t):
                if i is None:return 'wait'
                if target not in gt[j]:return 'absent'
                g=links[j].get(i)
                return 'unknown' if g is None else 'ok' if g==target else 'wrong'
            eligible=active and target in gt[t] and target in links[t].values()
            r=dict(split=split,seq=meta['seq'],s=s,target=target,t=t,source=meta['first']+t,tid=m.tid,
                   state=state,base=label(m.tid if box else None),start=start,eligible=int(eligible),
                   reason=z['reason'],alert=int(z['alert']),shadow_ms=round(ms,5))
            for mode in MODES:
                ids=z['rank'].get(mode,[])
                r[mode+'_id']=ids[0] if ids else None
                r[mode+'_rank']=next((k for k,i in enumerate(ids,1) if label(i)=='ok'),0)
            for policy in POLICIES:
                i=z['advice'].get(policy); r[policy]=i; r[policy+'_tag']=label(i)
                # Fixed-ID future audit, not used by Shadow. Stop at trial end.
                r[policy+'_follow']='' if i is None else ''.join(dict(ok='O',wrong='W',unknown='?',absent='A')[label(i,j)] for j in range(t,min(s+101,t+5)))
            yield r


def stats(records,split):
    a=[r for r in records if r['split']==split]; e=[r for r in a if r['eligible']]
    pauses=[r for r in a if r['start'] is not None]; locks=[r for r in a if r['state']=='LOCK']
    key=lambda r:(r['seq'],r['s'],r['target'],r['start'])
    def rate(n,d):return round(100*n/d,3) if d else None
    rankings=[];policies=[];episodes=[]
    for mode in MODES:
        ranks=[r[mode+'_rank'] for r in e]; one=ranks.count(1);three=sum(0<v<=3 for v in ranks)
        gain=sum(r['instant_rank']!=1 and r[mode+'_rank']==1 for r in e)
        loss=sum(r['instant_rank']==1 and r[mode+'_rank']!=1 for r in e)
        rankings.append(dict(split=split,mode=mode,n=len(e),top1=one,top3=three,pct1=rate(one,len(e)),pct3=rate(three,len(e)),gain=gain,loss=loss))
    for policy in POLICIES:
        tags=Counter(r[policy+'_tag'] for r in pauses)
        first={}
        for r in pauses:
            if r[policy] is not None: first.setdefault(key(r),r)
        tags1=Counter(r[policy+'_tag'] for r in first.values())
        delays=[r['t']-r['start'] for r in first.values()]
        for r in first.values():
            episodes.append({**{k:r[k] for k in ('split','seq','s','target','start','t','source','tid')},'policy':policy,'suggestion':r[policy],'tag':r[policy+'_tag'],'follow':r[policy+'_follow']})
        follows=[r[policy+'_follow'] for r in first.values() if len(r[policy+'_follow'])==5]
        policies.append(dict(split=split,policy=policy,n=len(pauses),ok=tags['ok'],wrong=tags['wrong'],unknown=tags['unknown'],absent=tags['absent'],wait=tags['wait'],wait_pct=rate(tags['wait'],len(pauses)),
                episodes=len(set(map(key,pauses))),first=len(first),first_ok=tags1['ok'],first_wrong=tags1['wrong'],first_unknown=tags1['unknown'],first_absent=tags1['absent'],
                first_wrong_pct=rate(tags1['wrong'],len(first)),median_wait_frames=statistics.median(delays) if delays else None,
                complete5=len(follows),stable5=follows.count('OOOOO'),wrong5=sum('W' in x for x in follows)))
    diag=dict(split=split,frames=len(a),selections=len(a)//100,active=len(pauses),eligible=len(e),expired=sum(r['state']=='RESELECT' for r in a),
              lock_ok=sum(r['base']=='ok' for r in locks),lock_ok_alert=sum(r['alert'] for r in locks if r['base']=='ok'),
              lock_wrong=sum(r['base']=='wrong' for r in locks),lock_wrong_alert=sum(r['alert'] for r in locks if r['base']=='wrong'),
              p95_ms=round(float(np.percentile([r['shadow_ms'] for r in a],95)),4))
    print(diag)
    for line in rankings: print(list(line.values()))
    for line in policies: print(list(line.values()))
    return rankings,policies,episodes,[diag]


def main():
    checks();OUT.mkdir(exist_ok=True,parents=True)
    allrows=[];seen=set();tables=[[],[],[],[]]
    for split,pattern in [('main','*[0-9]_next_color.npz'),('earlier','*[0-9]_color.npz')]:
        files=sorted((HERE/'cache').glob(pattern));assert len(files)==4
        for f in files:
            with np.load(f) as d:meta=json.loads(str(d['meta']))
            ids={(meta['seq'],meta['first']+j) for j in range(200)}
            assert seen.isdisjoint(ids);seen.update(ids)
            allrows.extend(replay(f,split))
        for table,items in zip(tables,stats(allrows,split)):table.extend(items)
    lookup={(r['seq'],r['s'],r['target'],r['t']):r for r in allrows if r['split']=='main'}
    def find(x,field):return lookup[x['seq'],int(x['selection_offset']),int(x[field]),int(x['frame_offset'])]
    checks_done=0
    for x in read(OLD/'paired_rank.csv'):
        if x['state']=='RESELECT':continue
        r=find(x,'gt');assert r['eligible'] and r['state']==x['state']
        for mode,prev in [('instant','base'),('last','last'),('mean','avg')]:
            for k in (1,3): assert int(0<r[mode+'_rank']<=k)==int(x[prev+str(k)])
        checks_done+=1
    assert checks_done==sum(r['eligible'] for r in lookup.values())==1537
    bad=[find(x,'gt') for x in read(OLD/'rank_regressions.csv')]; assert len(bad)==11
    hidden=[]
    for x in read(OLD/'manual_review/manual_review_index.csv'):
        r=find(x,'previous_gt'); assert r['tid']==int(x['byte_track_id']) and r['base'] in ('wrong','absent')
        hidden.append({'event':x['index'],**r})
    assert len(hidden)==18
    for name,data in zip(['ranking','policy','first_suggestions','diagnostics'],tables):save(name,data)
    save('regression11',bad);save('hidden18',hidden);save('trace',allrows)
    print('PASS shadow neutrality, timeout, frozen profile, scene disjointness, prior paired replay, regression11, hidden18')

if __name__=='__main__':main()
