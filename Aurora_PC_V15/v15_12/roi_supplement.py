"""Paired E08 initial-window probes. No live or frozen tracker changes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_12.audit_supplement import IDS,SESSION,OUT,read,table,cv,v,ProcessPoolExecutor

def probe(s):
    cv.setNumThreads(1);m,sel,ts,frames,live=v.load(s);x,y,r,b=m['roi'];results=[]
    other=next(i for i in IDS[2:] if i!=s['trial'])
    boxes={'original':m['roi'],'other':read(SESSION/other/'trial.json')['roi']}
    for tag,dx,dy,pad in [('left',-2,0,0),('right',2,0,0),('up',0,-2,0),('down',0,2,0),('in',0,0,-2),('out',0,0,2)]:
        boxes[tag]=[x+dx-pad,y+dy-pad,r+dx+pad,b+dy+pad]
    for label,box in boxes.items():
        for method,model in [(v.OLD,v.Foreground()),(v.NEW,v.Texture())]:
            row=dict(trial=s['trial'],method=method,roi=label,box=box);results.append(row)
            try:model.select(*sel[:3],box)
            except ValueError as e:row['error']=str(e);continue
            stats,obs=v.observe(model,frames,ts,m['selection'],m['events'][1]['frame'],s['proxy']-1,s['confirmed'],False)
            if label=='original' and method==v.OLD:assert all(a['state']==q[method+'_state'] for a,q in zip(obs,live))
            action=[o for o,q in zip(obs,live) if q['phase']=='ACTION'];bad=[o['frame'] for o in action if o['state']!='LOCK']
            row.update(selected=model.selection['selected'],fill=round(model.selection['fill'],3),quality=model.selection['quality'],n=len(action),locked=len(action)-len(bad),gaps=sum(i-1 not in bad for i in bad),first_missing=bad[0] if bad else '',available=sum(a['candidate'] is not None for a in action),end=obs[-1]['state'],post_lock=stats['post_lock'],total_lock=sum(o['state']=='LOCK' for o in obs))
    return results
if __name__=='__main__':
    sources=[s for s in v.sources()[0] if s['trial'] in IDS[2:]]
    with ProcessPoolExecutor(max_workers=2) as pool:lines=[r for batch in pool.map(probe,sources) for r in batch]
    assert len(lines)==32
    table('roi_sensitivity.csv',lines)
    for r in lines:print(r['trial'][:7],r['method'],r['roi'],r.get('selected'),r.get('locked'),r.get('gaps'),r.get('end'),r.get('error',''))
