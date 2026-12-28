from inputs import *
from v15_8.spatial import tracker,METHODS
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import time,hashlib,ast

def evaluate(s):
    cv.setNumThreads(1);sel,ts,im,d,logged=load(s);n=len(ts);first=s['proxy']-1;positive=s['case'] in ('C01','C02');ref_frames=[int(r['frame']) for r in logged if r['C_state']!='LOCK'];start=ref_frames[0]-1
    gray=[cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in im];depth=[filter_depth(z) for z in d];detail=[];summary=[];episodes=[]
    for k in METHODS:
        model=tracker(k);model.select(*sel);f=Stabilizer('D7');rr=[];terminal=False
        for j,t in enumerate(ts):
            e=model.update(int(t),gray[j],depth[j]);di=getattr(model,'diag',{})
            if k in ('B','C'):
                live=logged[j];assert (e.state,e.reason,str(e.box or ''))==tuple(live[k+'_'+a] for a in ['state','reason','box']),(s,k,j)
            if terminal:assert e.state=='RESELECT'
            terminal=e.state=='RESELECT'
            if e.reason.startswith('restored') and k!='V15.7':
                assert e.depth_m and min(e.votes,e.depth_votes)>=3 and int(t)>=model.cooldown_until
                if k!='no_temporal':assert e.confirmations>=4
            v=f.update(int(t)/1e9,e.depth_m*1000 if e.depth_m is not None else None,e.box,e.state=='LOCK',9,1)
            if e.state!='LOCK':assert not e.box and e.depth_m is None
            if e.depth_m is None:assert v.state!='OUTPUT'
            rr.append(dict(key=s['key'],method=k,frame=j+1,ts_ns=int(t),arrival_s=round(float(logged[j]['arrival_s']),4),state=e.state,reason=e.reason,box=e.box,z_m=e.depth_m,d7=v.state,candidate_mm=v.mm if v.state=='OUTPUT' else None,ap=e.votes,dv=e.depth_votes,hits=e.confirmations,budget=e.budget_s,score=round(e.score,5),**{col:di.get(col) for col in ['route','probe','whole','scale','reference_m','home','projected_m','log_error']}))
        lock=np.array([a['state']=='LOCK' for a in rr]);cand=np.array([a['candidate_mm'] is not None for a in rr]);z=np.array([a['z_m'] is not None for a in rr]);loss=next(i for i,a in enumerate(lock) if not a);res=[i for i,a in enumerate(rr) if a['reason'].startswith('restored')];segments=[]
        for b,items in groupby(range(loss,n),key=lambda i:lock[i]):
            if not b:continue
            ix=list(items);i=ix[0];q=ix[-1];segments.append((i,q));episodes.append(dict(key=s['key'],method=k,start=i+1,end=q+1,n=len(ix),reason=rr[i]['reason'],z_m=rr[i]['z_m'],hits=rr[i]['hits'],box=rr[i]['box'],before_proxy=i<first,depth_frames=int(z[ix].sum()),candidates=int(cand[ix].sum())))
        valid=next((i for i in range(first,n-2) if all(lock[i:i+3]&z[i:i+3])),None);last=segments[-1][0] if segments and lock[-1] else None
        stable=bool(last is not None and ts[-1]-ts[max(last,first)]>=2e9 and valid is not None and z[-1]);early=slice(loss,max(loss,first));post=slice(first,n);confirm=slice(s['confirmed'],n)
        summary.append(dict(key=s['key'],method=k,case=s['case'],frames=n,loss=loss+1,budget=rr[loss]['budget'],proxy=first+1,restores=';'.join(str(i+1) for i in res),early_locks=int(lock[early].sum()),early_candidates=int(cand[early].sum()),after_loss=int(lock[loss:].sum()),after_loss_candidates=int(cand[loss:].sum()),post_n=n-first,post_lock=int(lock[post].sum()),post_depth=int(z[post].sum()),post_candidates=int(cand[post].sum()),pauses=int((~lock[post]).sum()),confirm_n=n-s['confirmed'],confirm_locks=int(lock[confirm].sum()),confirm_candidates=int(cand[confirm].sum()),lock3_ms=round((ts[valid+2]-ts[first])/1e6,1) if valid is not None else None,re_losses=int(sum(lock[first:-1]&~lock[first+1:])),tail_n=n-max(last,first) if last is not None else 0,stable=int(stable),end=rr[-1]['state'],restore_2d=sum(a['reason']=='restored_2d' for a in rr),shift=sum(a['reason']=='restored_shift' for a in rr)))
        detail.extend(rr)
    return summary,detail,episodes

def main():
    a=sources();summary=[];detail=[];episodes=[];write('sources.csv',a)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for sm,fr,ep in pool.map(evaluate,a):
            summary.extend(sm);detail.extend(fr);episodes.extend(ep);print(sm[0]['key'],[(x['method'],x['restores'],x['tail_n'],x['early_locks']) for x in sm],flush=True)
    assert len(detail)==4860*len(METHODS)
    write('trials.csv',summary);write('frames.csv',detail);write('episodes.csv',episodes)
    stats=[]
    for k in METHODS:
        q=[r for r in summary if r['method']==k];pos=[r for r in q if r['case'] in ('C01','C02')];neg=[r for r in q if r not in pos];lags=[r['lock3_ms'] for r in pos if r['lock3_ms'] is not None];total=sum(r['post_n'] for r in pos)
        stats.append(dict(method=k,C01=sum(r['stable'] for r in pos if r['case']=='C01'),C02=sum(r['stable'] for r in pos if r['case']=='C02'),post_n=total,post_lock=sum(r['post_lock'] for r in pos),post_depth=sum(r['post_depth'] for r in pos),post_candidates=sum(r['post_candidates'] for r in pos),paused=sum(r['pauses'] for r in pos),pause_pct=round(100*sum(r['pauses'] for r in pos)/total,2),losses=sum(r['re_losses'] for r in pos),lag_n=len(lags),median_ms=round(float(np.median(lags)),1) if lags else None,positive_early=sum(r['early_locks'] for r in pos),neg_trials=sum(r['after_loss']>0 for r in neg),neg_locks=sum(r['after_loss'] for r in neg),neg_candidates=sum(r['after_loss_candidates'] for r in neg),neg_after_proxy=sum(r['post_lock'] for r in neg),restore_2d=sum(r['restore_2d'] for r in q),shift=sum(r['shift'] for r in q)))
    write('summary.csv',stats)
    write('versions.csv',[dict(file=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (ROOT/f for f in ['v15_6b/recovery.py','v15_6c/recovery.py','v15_7/recovery.py','v15_8/spatial.py','v15_8/inputs.py','v15_8/evaluate.py','v15_5d/stabilizer.py'])]);print('Matched B/C state reason box:',4860*2,'outputs',len(detail))
if __name__=='__main__':main()
