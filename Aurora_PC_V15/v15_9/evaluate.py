from records import *
from v15_9.adaptive import tracker,MODES
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import time,ast

def run_one(item):
    cv.setNumThreads(1);s,roi,tag,methods=item;sel,ts,im,d,live=load(s);p=ROOT/s['path'];m=read(p/'trial.json');n=len(ts);ref=s['proxy']-1;confirm=s['confirmed'];cue=m['events'][1]['frame'];release=m['events'][2]['frame']
    if roi is not None:sel=(*sel[:3],roi)
    gray=[cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in im];depth=[filter_depth(z) for z in d];summ=[];detail=[];episodes=[]
    for method in methods:
        model=tracker(method);f=Stabilizer('D7');rr=[];times=[];name=s['key'];common=dict(key=name,trial=s['trial'],group=s['group'],method=method,variant=tag,roi=tuple(sel[-1]))
        try:model.select(*sel)
        except ValueError as exc:
            if roi is None:raise
            summ.append(dict(**common,error=str(exc)));continue
        inner=getattr(model,'inner',None);terminal=False
        for j,t in enumerate(ts):
            t0=time.perf_counter_ns();e=model.update(int(t),gray[j],depth[j]);ms=(time.perf_counter_ns()-t0)/1e6;times.append(ms)
            di=model.diag;v=f.update(int(t)/1e9,None if e.depth_m is None else 1000*e.depth_m,e.box,e.state=='LOCK',9,m['selection'])
            if terminal:assert e.state=='RESELECT'
            terminal=e.state=='RESELECT'
            if e.reason.startswith('restored'):
                assert e.depth_m and min(e.votes,e.depth_votes)>=3 and e.confirmations>=4 and int(t)>=model.cooldown_until
                # The final confirmation frame may carry a new local route;
                # continuity is checked by saved hits/dv and the strict gate below.
            if e.state!='LOCK':assert e.box is None and e.depth_m is None
            if e.depth_m is None:assert v.state!='OUTPUT'
            mm=v.mm if v.state=='OUTPUT' else None
            if method=='V15.8' and roi is None and s['case'].startswith('D'):
                for key,val in [('state',e.state),('reason',e.reason),('box',e.box),('z_m',e.depth_m),('candidate_mm',mm)]:
                    assert live[j]['V15.8_'+key]==('' if val is None else str(val)),(s,key,j)
            rr.append(dict(key=name,method=method,frame=j+1,ts=int(t),sec=round(float(live[j]['arrival_s']),4),state=e.state,reason=e.reason,box=e.box,z=e.depth_m,candidate=mm,ap=e.votes,dv=e.depth_votes,hits=e.confirmations,d7=v.state,ms=round(ms,4),**{c:di.get(c) for c in 'route probe whole scale inner_reason inner_score inner_scale inner_ap inner_dv inner_error inner_z plane_score plane_votes repair'.split()}))
        lock=np.array([v['state']=='LOCK' for v in rr]);z=np.array([v['z'] is not None for v in rr]);can=np.array([v['candidate'] is not None for v in rr]);lost=next((j for j in range(cue,n) if not lock[j]),n);end=next((j for j in range(lost,n) if rr[j]['state']=='RESELECT'),n)
        ret=[i for i,a in enumerate(rr) if a['reason'].startswith('restored')];last_n=next((j for j,v in enumerate(lock[ref:][::-1]) if not v),n-ref);tail=round((ts[-1]-ts[n-last_n])*1e-9,4) if last_n else 0.
        valid=next((i for i in range(ref,n-2) if all(lock[i:i+3]&z[i:i+3])),None);lag=round((ts[valid+2]-ts[ref])*1e-6,2) if valid is not None else None
        for status,ix in groupby(range(n),key=lock.__getitem__):
            a=list(ix);i=a[0];episodes.append(dict(key=name,method=method,locked=bool(status),first=i+1,last=a[-1]+1,reason=rr[i]['reason'],n=len(a),depth=int(z[a].sum()),candidate=int(can[a].sum()),box=rr[i]['box']))
        summ.append(dict(**common,error='',inner=inner,n=n,loss=lost+1 if lost<n else None,restores=';'.join(str(i+1) for i in ret),reloss=int(sum(lock[lost:-1]&~lock[lost+1:])),timeout=end+1 if end<n else None,after_loss_lock=int(lock[lost:].sum()),after_loss_candidates=int(can[lost:].sum()),early=int(lock[lost:ref].sum()),ref=ref+1,ref_n=n-ref,ref_lock=int(lock[ref:].sum()),ref_z=int(z[ref:].sum()),ref_can=int(can[ref:].sum()),post_n=n-confirm,post_lock=int(lock[confirm:].sum()),post_can=int(can[confirm:].sum()),action_n=release-cue,action_lock=int(lock[cue:release].sum()),action_z=int(z[cue:release].sum()),action_can=int(can[cue:release].sum()),lag3_ms=lag,tail_n=last_n,tail_s=tail,stable=int(tail>=2 and valid is not None and z[-1]),stable3=int(tail>=3 and valid is not None and z[-1]),repairs=sum(bool(a['repair']) for a in rr),inner_restores=sum(rr[i]['route']=='inner' for i in ret),final=rr[-1]['state'],median_ms=round(float(np.median(times)),3),p95_ms=round(float(np.percentile(times,95)),3)))
        if roi is None:detail.extend(rr)
    return summ,detail,episodes

def save_all(name,data):
    keys=list(dict.fromkeys(k for r in data for k in r));write(name,[{k:r.get(k) for k in keys} for r in data])

def aggregate(sm):
    out=[]
    for k in MODES:
        items=[x for x in sm if x['method']==k];neg=[x for x in items if x['group']=='negative']
        for group,positives in [('all',[x for x in items if x['group']=='return']),('AB',[x for x in items if x['group']=='return' and x['key'][0]!='D']),('main_D',[x for x in items if x['group']=='return' and len(x['key'])==3])]:
            total=lambda field:sum(x[field] for x in positives)
            out.append(dict(method=k,group=group,n=len(positives),stable=total('stable'),stable3=total('stable3'),ref_n=total('ref_n'),ref_lock=total('ref_lock'),ref_z=total('ref_z'),ref_can=total('ref_can'),reloss=total('reloss'),pause_pct=round(100*(1-total('ref_lock')/total('ref_n')),3),early=total('early'),post_n=total('post_n'),post_lock=total('post_lock'),post_can=total('post_can'),repairs=total('repairs'),inner=total('inner_restores')))
        print(k,out[-3], 'neg',sum(x['after_loss_lock'] for x in neg))
    write('summary.csv',out)

def main():
    ss=sources();write('sources.csv',ss);sm=[];fr=[];ep=[]
    with ProcessPoolExecutor(max_workers=4) as workers:
        for a,b,c in workers.map(run_one,[(s,None,'original',MODES) for s in ss]):
            sm.extend(a);fr.extend(b);ep.extend(c);print(a[0]['key'],[(x['ref_lock'],x['ref_can'],x['reloss'],x['early']) for x in a],flush=True)
    assert len(fr)==8699*len(MODES)
    prior={(r['key'],int(r['frame'])):r for r in rows(ROOT/'results/v15_8/frames.csv') if r['method']=='V15.8'};assert len(prior)==4860
    for a in fr:
        if a['method']=='V15.8' and a['key'][0]!='D':
            r=prior[a['key'],a['frame']]
            for name,orig in [('state','state'),('reason','reason'),('box','box'),('z','z_m'),('candidate','candidate_mm')]:
                v=a[name];assert r[orig]==('' if v is None else str(v)),(a['key'],a['frame'],name,r[orig],v)
    write('trials.csv',sm);write('frames.csv',fr);write('episodes.csv',ep);aggregate(sm)
    write('versions.csv',[dict(file=key,sha256=v) for key,v in {**versions(),**{'v15_9/'+p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}}.items()])
if __name__=='__main__':main()
