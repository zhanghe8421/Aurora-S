"""Development-only single-anchor probe, frozen first-frame geometry."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_10.evaluate import inputs,cv,np,filter_depth,Continuity,ProcessPoolExecutor,records
from v15_10.challenge import sample

def test(s):
    cv.setNumThreads(1)
    sel,ts,ims,d,rr=records.load(s) if s['batch']=='history' else (*sample(s),None)
    _,g,z,(x,y,r,b)=sel;cx=(x+r)//2;cy=(y+b)//2
    m=np.median(z[cy-5:cy+5,cx-5:cx+5]);mask=(abs(z-m)<max(.035,.1*m)).astype('u1');_,ids,stats,cent=cv.connectedComponentsWithStats(mask);idx=ids[cy,cx];l,t,w,h,n=map(int,stats[idx]);a,c=np.rint(cent[idx]+.5).astype(int)
    boxes={'bbox':(l,t,l+w,t+h)};base=2*round(min(w,h)/2)
    for f in [1.,.9,.8,.7,.6]:
        k=round(base*f/2);boxes[str(f)]=(a-k,c-k,a+k,c+k)
    out=[];gray=[cv.cvtColor(im,cv.COLOR_BGR2GRAY) for im in ims];depth=[filter_depth(z) for z in d]
    for name,box in boxes.items():
        model=Continuity();lock=[];re=[]
        try:model.select(*sel[:3],tuple(map(int,box)))
        except ValueError:out.append((name,box,'invalid'));continue
        for i,t in enumerate(ts):
            e=model.update(int(t),gray[i],depth[i]);lock.append(e.state=='LOCK')
            if e.reason.startswith('restored'):re.append(i+1)
        out.append((name,box,model.inner,re[:4],sum(lock[s['proxy']-1:]),len(ts)-s['proxy']+1,lock[-1]))
    return s['key'],out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        for k,rr in pool.map(test,[s for s in inputs() if s['case']=='D04']):print(k,*rr,sep='\n')
