"""Additional perturbations and constructed substitutions, never counted as new trials."""
from pathlib import Path
import sys,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_13.evaluate import sources,load,cv,np,write,OLD,NEW,Texture,Foreground,observe,Counter,ProcessPoolExecutor
from v15_13.texture import layout


def shifts():
    for k in (2,4):
        for tag,dx,dy,dw in [('left',-k,0,0),('right',k,0,0),('up',0,-k,0),('down',0,k,0),('in',0,0,-k),('out',0,0,k)]:yield tag,k,dx,dy,dw

def perturb(s):
    cv.setNumThreads(1);m,sel,ts,frames,_=load(s);x,y,r,b=sel[-1];results=[];cache={};neg=s['group']=='negative'
    for variant,k,dx,dy,dw in shifts():
        box=x+dx-dw,y+dy-dw,r+dx+dw,b+dy+dw
        for tag,obj in ((OLD,Foreground(extended=neg)),(NEW,Texture(extended=neg))):
            rec=dict(case=s['key'],variant=variant,pixels=k,box=box,method=tag)
            try:obj.select(*sel[:3],box)
            except ValueError as exc:results.append(dict(**rec,status='INVALID',error=str(exc)));continue
            key=(tag,obj.roi,obj.selection['action'])
            if key not in cache:cache[key]=observe(obj,frames,ts,m['selection'],m['events'][1]['frame'],s['proxy']-1,s['confirmed'],neg)[0]
            results.append(dict(**rec,**obj.selection,**cache[key]))
    return results


def controlled(all_s):
    s=next(i for i in all_s if i['key']=='E09');m,sel,ts,frames,_=load(s);seed=Texture();seed.select(*sel)
    assert len(seed.adaptive)==13 and not seed.fixed
    for f,tiles in seed.panels.items():
        mask=np.zeros(seed.templates[f].shape,bool)
        for u,v,q in tiles:
            rect=mask[v:v+len(q),u:u+len(q)];assert not rect.any() and q.std()>=6;rect[:]=True
    assert not layout(np.full((40,40),130,'u1'),np.ones((40,40),bool))
    # Replay up to the final covered frame, then present a fixed test observation.
    g,z=frames[105];x,y,r,b=seed.roi;blank=np.zeros_like(z);bg=np.full_like(g,80)
    dual=g.copy();zd=z.copy();dual[y:b,r+5:r+5+r-x]=g[y:b,x:r];zd[y:b,r+5:r+5+r-x]=z[y:b,x:r]
    stripe=g.copy();stripe[y+14:b,x:r]=45
    forged=g.copy();forged[y+14:b,x:r]=np.random.default_rng(1513).integers(20,240,(b-y-14,r-x),dtype='u1')
    conflict=z.copy();conflict[y+14:b,x:r]=.65
    less=g.copy();u,v,c=seed.panels[1.][0];less[y+v:y+v+len(c),x+u:x+u+len(c)]=120
    scenarios={'same_frame':(g,z),'blank':(bg,blank),'duplicate':(dual,zd),'missing_z':(g,blank),'depth_conflict':(g,np.full_like(z,.65)),
               'copied_band':(stripe,z),'different_body':(forged,z),'body_depth_conflict':(g,conflict),'missing_tile':(less,z),'identical_clone':(g,z)}
    for code in ['E07','E05']:
        a=next(i for i in all_s if i['key']==code);scenarios['cut_'+code]=load(a)[3][-1]
    rows=[]
    for name,obj in [('fixed',Foreground()),('adaptive_only',Texture(check_context=False)),(NEW,Texture())]:
        obj.select(*sel)
        for j in range(99):obj.update(int(ts[j]),*frames[j])
        assert obj.state!='LOCK'
        for test,pair in scenarios.items():
            model=copy.deepcopy(obj);locked=measured=0;reasons=Counter()
            for j in range(99,113):
                e=model.update(int(ts[j]),*pair);reasons[model.diag.get('competition',e.reason)]+=1
                locked+=int(e.state=='LOCK');measured+=int(e.depth_m is not None)
                if e.state!='LOCK':assert e.box is None and e.depth_m is None
            rows.append(dict(test=test,method=name,n=14,locked=locked,measured=measured,reasons=dict(reasons)))
    write('synthetic',rows)
    for q in rows:
        if q['method']==NEW:print(q,flush=True)
    for r in rows:
        if r['method']!=NEW:continue
        if r['test'] in ('same_frame','identical_clone'):assert r['locked']==11,r
        else:assert r['locked']==r['measured']==0,r
    return rows


def substitute(src):
    s=next(i for i in src if i['key']=='E07');m,sel,ts,frames,_=load(s);x,y,r,b=sel[-1];rr=[]
    for margin in (0,2):
        for method,cls in [(OLD,Foreground),(NEW,Texture)]:
            obj=cls(extended=True);obj.select(*sel[:3],(x+margin,y+margin,r-margin,b-margin))
            for i in range(119):obj.update(int(ts[i]),*frames[i])
            assert obj.state!='LOCK'
            for scene in ('original_splice','replacement'):
                tr=copy.deepcopy(obj);n=0;meas=0;hits=[];reasons=Counter()
                for j in range(119,159):
                    g,z=frames[j-119 if scene=='original_splice' else j]
                    e=tr.update(int(ts[j]),g,z);n+=int(e.state=='LOCK');meas+=int(e.depth_m is not None)
                    if e.reason.startswith('restored'):hits.append(j+1)
                    reasons[tr.diag.get('competition',e.reason)]+=1
                rr.append(dict(margin=margin,method=method,scene=scene,frames=40,restores=hits,locked=n,measured=meas,reasons=dict(reasons)))
                if method==NEW:assert (n>0 if scene=='original_splice' else n==0),rr[-1]
    write('splice',rr);print('splice',[(i['margin'],i['method'],i['scene'],i['locked']) for i in rr])

if __name__=='__main__':
    cv.setNumThreads(1);src=sources()[0];rows=controlled(src);substitute(src)
    target=[s for s in src if s['key'] in ('E05','E06','E07','E09')]
    with ProcessPoolExecutor(max_workers=3) as pool:out=[r for group in pool.map(perturb,target) for r in group]
    write('perturb',out);print(Counter((r['case'],r['method'],r['status']) for r in out))
    print('risks',[(a['case'],a['variant'],a['method']) for a in out if a.get('risk')]);print('PASS',len(out),len(rows))
