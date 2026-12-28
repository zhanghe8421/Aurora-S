"""Same nine-point family represented by centre click; no ranking vs ranked."""
from replay import *
from v15_16.bridge import Bridge

def job(s):
    cv.setNumThreads(1);m,sel,ts,frames,_=data.load(s);x,y,r,b=sel[-1]
    surf,_,boxes=plan(sel[1],sel[2],((x+r)//2,(y+b)//2));neg=s['group']=='negative';cue=m['events'][1]['frame'];end=m['events'][2]['frame']
    res=[]
    for idx,box in enumerate(boxes):
        model=Bridge(extended=neg)
        try:model.select(*sel[:3],box)
        except ValueError:continue
        if abs(model.anchor-surf.depth)>max(.035,.1*surf.depth):continue
        metrics,obs=observe(model,frames,ts,m['selection'],cue,s['proxy']-1,s['confirmed'],neg)
        part=obs[cue:end]
        res.append(dict(key=s['key'],index=idx,box=box,roi=model.roi,quality=model.selection['quality'],n=len(part),locked=sum(a['state']=='LOCK' for a in part),usable=sum(a['candidate'] is not None for a in part),status=metrics['status']))
    best=max(res,key=lambda q:q['quality']);res[0]['first']=True;best['highest_quality']=True
    return res
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:rr=[r for group in pool.map(job,data.cohort()) for r in group]
    write('ablation',rr)
    for tag in ['first','highest_quality']:
        a=[r for r in rr if r.get(tag)];print(tag,[(r['key'],r['status'],r['locked']) for r in a]);print(sum(r['locked'] for r in a if r['key'] not in ('F08','F09')))
