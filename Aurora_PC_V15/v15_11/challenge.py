"""Controlled image substitutions at the old D04-2 incident, not new trials."""
from pathlib import Path
import sys,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_11.evaluate import inputs,sample,cv,np,filter_depth,store,BASE,NEW,ABL,Continuity,Foreground

def main():
    cv.setNumThreads(1);src=inputs();sel,ts,im,d=sample(src[-4]);idx=322;orig=Continuity();models={BASE:orig,ABL:Foreground(competition=False),NEW:Foreground()}
    for name,tr in models.items():
        tr.select(*sel)
        for i in range(idx):e=tr.update(int(ts[i]),cv.cvtColor(im[i],cv.COLOR_BGR2GRAY),filter_depth(d[i]))
        assert e.state=='LOCK',(name,e)
    frame=cv.cvtColor(im[idx],cv.COLOR_BGR2GRAY);depth=filter_depth(d[idx]);blank=np.zeros_like(depth)
    c,_=orig._local_candidate(frame,depth,0);_,x,y,_,_,_,f=c;u,v,tmp=orig.inner_bank[f];u+=x;v+=y;sl=np.s_[v:v+len(tmp),u:u+len(tmp)]
    only=np.full_like(frame,100);only[sl]=frame[sl];random=np.random.default_rng(159).integers(40,200,frame.shape,dtype=np.uint8);random[sl]=frame[sl]
    tests=dict(unchanged=(frame,depth),empty=(np.full_like(frame,100),blank),no_depth=(frame,blank),depth_conflict=(frame,np.full_like(depth,.65)),only_core=(only,depth),random_ring=(random,depth),exact_clone=(frame,depth))
    for s in src[-2:]:
        _,_,images,z=sample(s);tests['cut_'+s['key']]=(cv.cvtColor(images[-1],cv.COLOR_BGR2GRAY),filter_depth(z[-1]))
    rows=[]
    for mode,(g,z) in tests.items():
        for key,model in models.items():
            for cover in (0,14):
                clone=copy.deepcopy(model);n=depth_n=0
                for i in range(idx,idx+cover+14):
                    image,dd=(tests['empty'] if i<idx+cover else (g,z));e=clone.update(int(ts[i]),image,dd)
                    if e.state!='LOCK':assert e.box is None and e.depth_m is None
                    if i>=idx+cover:n+=int(e.state=='LOCK');depth_n+=int(e.depth_m is not None)
                rows.append(dict(test=mode,cover=cover,method=key,locked=n,measured=depth_n))
    for r in rows:
        if r['method']!=NEW:continue
        if r['test'] in ('only_core','random_ring','empty','depth_conflict','cut_D08','cut_D09'):
            assert r['locked']==r['measured']==0,r
        if r['test']=='no_depth':assert r['measured']==0 and (not r['cover'] or not r['locked']),r
        if r['test']=='unchanged':assert r['locked']==(11 if r['cover'] else 14),r
    store('challenge',rows)
    for a in rows[::6]:print(a['test'],[(x['method'],x['cover'],x['locked'],x['measured']) for x in rows if x['test']==a['test']])
    # Validate the veto with two spatially distinct detections at equal depth.
    obj=models[NEW];g=sel[1];z=sel[2];x,y,r,b=obj.roi
    c=(1.,x,y,4,4,obj.anchor,1.);g2=g.copy();d2=z.copy();step=r-x+2
    assert obj._compete(c,g,z,3)=='supported'
    g2[y:b,x+step:r+step]=g[y:b,x:r];d2[y:b,x+step:r+step]=z[y:b,x:r]
    assert obj._compete(c,g2,d2,3)=='ambiguous'
    for bad in [np.zeros_like(z),np.full_like(z,np.nan)]:
        try:obj.select(0,g,bad,sel[-1])
        except ValueError:assert obj.state=='IDLE'
        else:raise AssertionError('bad depth accepted')
    print('PASS equal-peak veto and invalid depth')
if __name__=='__main__':main()
