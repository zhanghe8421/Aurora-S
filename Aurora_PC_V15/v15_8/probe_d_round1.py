"""Additional counterfactuals: never alter recordings or use results as live evidence."""
from audit_d_round1 import *
from v15_8.spatial import tracker

def probe(s):
    cv.setNumThreads(1);case,size,place=s;meta=next(x for x in sources()[1] if x['case']==case);p=S/meta['trial_id'];im,d=frames(p,meta['frames']);ts=np.fromfile(p/'ts.i64',dtype='<i8');roi=meta['roi'];x,y,b,h=roi
    if size:
        cx=(x+b)//2;cy=(y+h)//2;roi=[cx-size//2,cy-size//2+1,cx+size//2,cy+size//2-1]
    with np.load(p/'selection.npz') as a:init=(int(a['ts_ns']),cv.cvtColor(a['bgr'],cv.COLOR_BGR2GRAY),a['z_m'],roi)
    start={'D08':171,'D09':141}.get(case);idx=list(range(len(ts)))
    if place:idx=idx[:place-1]+idx[start-1:]
    stats=[]
    for k in (['V15.8'] if case=='D04' else list(TAGS)):
        m=tracker(k);res=dict(case=case,method=k,roi=roi,source_start=start,insert_at=place,frames=len(idx),select_error='',before_lock=None,loss=None,restores=None,lock_after=None,depth_after=None,tail=None,final=None,weak_whole=None,peak=None,box=None)
        try:m.select(*init)
        except ValueError as exc:res['select_error']=str(exc);stats.append(res);continue
        es=[];peaks=[];weak=0
        for i,j in enumerate(idx):
            t=int(ts[j]) if not place or i<place-1 else int(ts[place-1])+int(ts[j]-ts[start-1]);e=m.update(t,cv.cvtColor(im[j],cv.COLOR_BGR2GRAY),filter_depth(d[j]));es.append(e);di=getattr(m,'diag',{})
            if di.get('probe')=='weak_whole':weak+=1
            if 'whole' in di:peaks.append(di['whole'])
        ix=next((i for i,e in enumerate(es) if e.state!='LOCK'),len(es));restores=[i for i,e in enumerate(es) if e.reason.startswith('restored')];after=es[place-1 if place else 107:];res.update(before_lock=sum(e.state=='LOCK' and e.depth_m is not None for e in es[32:42]),loss=ix+1,restores=';'.join(str(i+1) for i in restores),lock_after=sum(e.box is not None for e in after),depth_after=sum(e.depth_m is not None for e in after),tail=sum(1 for _ in itertools.takewhile(lambda e:e.state=='LOCK',reversed(es))),final=es[-1].state,weak_whole=weak,peak=round(max(peaks),4) if peaks else None,box=es[restores[0]].box if restores else None);stats.append(res)
    return stats
if __name__=='__main__':
    tests=[('D04',s,None) for s in (None,38,34,30,26,24,22,20)]+[(c,None,t) for c in ('D08','D09') for t in (96,112)]
    with ProcessPoolExecutor(max_workers=4) as pool:stats=[r for batch in pool.map(probe,tests) for r in batch]
    write('counterfactual.csv',stats)
    for r in stats:print(*r.values())
