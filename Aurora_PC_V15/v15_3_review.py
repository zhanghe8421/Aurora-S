"""Independent checks, delayed diagnostics and visual audit panels from original frames."""
from collections import Counter,defaultdict
import numpy as np
import cv2 as cv
from v15_3_eval import OUT,read,save,key,load,evaluate,Shadow,Evidence,POL
from v15_2_shadow import overlap

def tests():
    im=np.random.default_rng(42).integers(0,255,(100,100),dtype=np.uint8)
    seed=(10,10,40,40,1,.9);box=[10,10,40,40,.9,0];ref=Shadow(0,im,seed)
    model=Evidence();ad=dict(advice={},rank={'instant':[4],'dual':[4]})
    def step(t,track=True,state='SEARCH',extra=False):
        return model.step(t,im,state,1,ref,ad,[box,box] if extra else [box],{0:4} if track else {})
    assert step(1,False)['bridge'] is None and step(2)['bridge'] is None and step(3)['bridge']==4
    assert step(4,extra=True)['support'] is None
    assert step(5,False)['bridge'] is None and step(7)['bridge'] is None and step(8)['bridge'] is None
    for state in ('LOCK','PREDICT','RESELECT','SEARCH','SEARCH','SEARCH'):
        out=step(model.last+1,state=state);assert not any(out[k] for k in ('support','bridge','check'))
    assert ref.anchor==0 and ref.initial is ref.frozen

def diagnostics():
    trace=read(OUT/'trace.csv');episodes=read(OUT/'episodes.csv');summary=read(OUT/'policy.csv')
    assert len(episodes)==313 and len(trace)==25600
    groups=defaultdict(list);runs={};stats=Counter();count=Counter()
    for r in trace:
        group=key(r)[:4];streak=runs.get(group,0)+1 if r['state']=='LOCK' and r['raw_alarm']=='1' else 0;runs[group]=streak
        if r['state']=='LOCK':
            count[r['base']]+=1
            for n in (1,2,3,5):
                if streak>=n:stats[r['base'],n]+=1
            assert all(not r[k] for k in POL)
        if r['start']:groups[key(r,'start')].append(r)
    assert len(groups)==len(episodes)
    for p in episodes:
        win=groups[key(p,'start')]
        for k in POL:
            first=next((x for x in win if x[k]),None)
            assert (first[k+'_tag'] if first else 'skip')==p[k]
    for s in summary:
        part=[p for p in episodes if s['split']=='all' or p['split']==s['split']];k=s['policy']
        c=Counter(p[k] for p in part)
        assert all(c[x]==int(s[x]) for x in ('ok','wrong','skip','unknown','absent'))
        assert len(part)-c['skip']==int(s['issued']) and sum(p[k+'_follow']=='OOOOO' for p in part)==int(s['ok5'])
    alarm=[dict(frames=n,tag=k,hits=stats[k,n],total=count[k],percent=round(100*stats[k,n]/count[k],2)) for n in (1,2,3,5) for k in ('ok','wrong')]
    print(alarm);save('alarm_streak',alarm)
    for k in ('add_only','assisted'):
        print(k,Counter((p['guard'],p[k]) for p in episodes));print('changed',sum(p['guard_source']!=p[k+'_source'] for p in episodes))
    changes=[p for p in episodes if p['guard_source']!=p['add_only_source'] or p['guard_id']!=p['add_only_id']]
    for p in changes:print('bridge change',tuple(p[k] for k in ('seq','s','target','guard','guard_source','add_only','add_only_source','add_only_follow')))
    if changes:save('bridge_changes',changes)

def panels():
    audit=read(OUT/'audit19.csv');tiles={};engine=evaluate.engine
    for p in sorted((OUT/'observations').glob('*.json')):
        meta,frames,rows,gt,links,obs,rl=load(p)
        seq=meta['seq'];first=meta['first'];cam,start=next((k,a) for k,(b,a) in engine.SEQUENCES.items() if seq==b)
        for n,r in enumerate(audit,1):
            t=int(r['source'])-first
            if r['seq']!=seq or not 0<=t<200:continue
            g=int(r['target']);i=int(r['chosen']);a=gt[t][g];b=next(b for b in rows[t] if b[4]==i)
            assert links[t][i]!=g and abs(max(overlap(a,d) for d in obs[t]['det'])-float(r['best_raw_iou']))<1e-5
            j=r['raw_match'] or r['best_raw_idx'];d=obs[t]['det'][int(j)] if j else None
            im=engine.fish_frame(cam,int(r['source'])-start);h,w=im.shape[:2];assert (w,h)==(1920,1080)
            region=np.array([v[:4] for v in (a,b,d) if v is not None])*[w/416,h/224,w/416,h/224]
            lo=region[:,:2].min(0);hi=region[:,2:].max(0);center=(lo+hi)/2
            width=min(w,max(500,int(max(hi[0]-lo[0],(hi[1]-lo[1])*16/9)*1.25)));height=round(width*9/16)
            x,y=[int(np.clip(z-l/2,0,m-l)) for z,l,m in zip(center,(width,height),(w,h))]
            panel=cv.resize(im[y:y+height,x:x+width],(480,270),interpolation=cv.INTER_AREA)
            panels=[]
            for k,rect in enumerate((a,d,b)):
                sub=panel.copy();color=[(105,245,65),(20,210,255),(65,65,255)][k]
                if rect is not None:
                    pt=np.rint((np.array(rect[:4])*[w/416,h/224,w/416,h/224]-[x,y,x,y])*480/width).astype(int)
                    cv.rectangle(sub,tuple(pt[:2]),tuple(pt[2:]),color,2,cv.LINE_AA)
                sub=cv.copyMakeBorder(sub,34,0,0,0,cv.BORDER_CONSTANT,value=(32,28,21))
                title=[f"{n:02} {seq} F{t+first}   GT {g}",('No overlap' if d is None else f"YOLO {j}  conf {d[4]:.3f}  IoU {overlap(a,d):.3f}"),f"Advice ID {i} -> GT {links[t][i]}"][k]
                cv.putText(sub,title,(12,24),cv.FONT_HERSHEY_SIMPLEX,.62,color,1,cv.LINE_AA);panels.append(sub)
            tiles[n]=np.hstack(panels)
    assert len(tiles)==19
    for i in range(1,20,5):
        page=np.vstack([tiles[j] for j in range(i,min(i+5,20))]);(OUT/f'cases_{i:02}.jpg').write_bytes(cv.imencode('.jpg',page,[cv.IMWRITE_JPEG_QUALITY,94])[1].tobytes())
    (OUT/'example.jpg').write_bytes(cv.imencode('.jpg',tiles[4],[cv.IMWRITE_JPEG_QUALITY,95])[1].tobytes())

if __name__=='__main__':tests();diagnostics();panels()
