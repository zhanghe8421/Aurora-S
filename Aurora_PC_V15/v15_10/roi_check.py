"""Selection stress on the same recordings, not independent trials."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_10.evaluate import ROOT,read,inputs,store,cv,filter_depth,LongSearch,Adaptive,Continuity,ProcessPoolExecutor
from v15_10.challenge import sample

def test(item):
    cv.setNumThreads(1);s,tag,dx,dy,dw=item;sel,ts,ims,d=sample(s);x,y,r,b=sel[3];box=x+dx-dw,y+dy-dw,r+dx+dw,b+dy+dw
    results=[];negative=s['group']=='negative'
    for name,model in [('V15.9',LongSearch('V15.9') if negative else Adaptive('V15.9')),('V15.10',Continuity(extended=negative))]:
        row=dict(trial=s['trial'],case=s['key'],variant=tag,box=box,method=name,negative=int(negative))
        try:model.select(*sel[:3],box)
        except ValueError:
            results.append(dict(**row,status='INVALID'));continue
        lock=[];re=[];hand=[]
        for i,t in enumerate(ts):
            e=model.update(int(t),cv.cvtColor(ims[i],cv.COLOR_BGR2GRAY),filter_depth(d[i]));lock.append(e.state=='LOCK')
            if e.reason.startswith('restored'):re.append(i+1)
            if model.diag.get('handover'):hand.append(i+1)
            if e.state!='LOCK':assert e.depth_m is None and e.box is None
        cue=read((ROOT/s['path'])/'trial.json')['events'][1]['frame'];init=all(lock[cue-10:cue]);lost=next((i for i in range(cue,len(lock)) if not lock[i]),len(lock))
        back=next((i for i in re if i>lost),None);risk=bool(negative and (lost==len(lock) or any(lock[lost:])))
        status='BAD_START' if not init else ('RISK' if risk else 'ABSENT') if negative else 'NO_RETURN' if not back or not lock[-1] else 'BREAK' if not all(lock[back-1:]) else 'CONTINUOUS'
        results.append(dict(**row,status=status,risk=int(risk),first=back,hand=hand,ref_lock=sum(lock[s['proxy']-1:]),ref_n=len(lock)-s['proxy']+1))
    return results
if __name__=='__main__':
    from collections import Counter
    shifts=[('L',-2,0,0),('R',2,0,0),('U',0,-2,0),('D',0,2,0),('small',0,0,-2),('large',0,0,2)]
    with ProcessPoolExecutor(max_workers=5) as pool:rr=[r for pair in pool.map(test,[(s,*q) for s in inputs()[-5:] for q in shifts]) for r in pair]
    store('roi_check.csv',rr);print(Counter((r['method'],r['negative'],r['status']) for r in rr));print('risks',[x for x in rr if x.get('risk')]);print('differences',[(a['case'],a['variant'],a['status'],b['status']) for a,b in zip(rr[::2],rr[1::2]) if a['status']!=b['status']])
