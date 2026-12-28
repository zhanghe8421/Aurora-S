"""Real aquarium backgrounds + synthetic labeled targets. No device session."""
from evaluate import base,save
from fusion import Fusion,Config,HERE,engine,cv,np
from math import sin,pi,dist
import pc_v1_check as original
from time import perf_counter


def tank():
    cap=cv.VideoCapture(engine.TANK)
    try:
        for i in range(600):
            ok,bgr=cap.read();assert ok
            x,y,hidden=original.truth(i)
            yield cv.cvtColor(cv.resize(bgr,(416,224),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY), (x*416/1920,y*224/1080,(x+140)*416/1920,(y+92)*224/1080),hidden
    finally:cap.release()


def scale_scene(seed,duplicate=False):
    cap=cv.VideoCapture(str(engine.ROOT/'sim/data/underwater_pool/raw/45376_tropical_fish_in_aquarium.mp4'))
    rng=np.random.default_rng(seed)
    plate=cv.resize(rng.integers(15,230,(7,10),dtype=np.uint8),(48,32),interpolation=cv.INTER_NEAREST)
    cv.putText(plate,'A7',(5,23),0,.72,255,2,cv.LINE_AA)
    try:
        for i in range(180):
            ok,bgr=cap.read();assert ok
            g=cv.cvtColor(cv.resize(bgr,(416,224),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
            scale=1+.26*sin(2*pi*i/151);w,h=round(48*scale),round(32*scale)
            x=round(100+.65*i-w/2);y=round(110+10*sin(i/33)-h/2)
            hidden=78<=i<103
            tile=cv.resize(plate,(w,h),interpolation=cv.INTER_CUBIC)
            if not hidden:g[y:y+h,x:x+w]=tile
            if duplicate and i>=78:
                g[y:y+h,x+75:x+75+w]=tile
            if not duplicate:
                g[140:172,297:345]=cv.flip(plate,1)
            g=np.clip(cv.GaussianBlur(g,(3,3),.65).astype(float)+rng.normal(0,3,g.shape),0,255).astype(np.uint8)
            yield g,(x,y,x+w,y+h),hidden
    finally:cap.release()


def score(name,items,fps):
    result=[];trace=[]
    for mod,version in [(base,'V13D'),(None,'V14')]:
        tracker=base.Fusion(fps) if mod else Fusion(fps);cfg=base.Config() if mod else Config()
        counts=dict(correct=0,off=0,hold=0,hidden_out=0,hidden_hold=0);times=[];errors=[];recover=None;last_hidden=None
        try:
            for i,(gray,gt,hidden) in enumerate(items):
                before=perf_counter();a=tracker.step((round(i*1e9/fps),gray,None,None),cfg)
                if not i:
                    tracker.select(a,tuple(round(v) for v in gt));continue
                times.append(1000*(perf_counter()-before));err=None
                if hidden:last_hidden=i;status='hidden_out' if a.box else 'hidden_hold'
                elif not a.box:status='hold'
                else:
                    center=lambda b:((b[0]+b[2])/2,(b[1]+b[3])/2)
                    err=dist(center(gt),center(a.box));errors.append(err)
                    status='correct' if err<=5 else 'off'
                    if last_hidden is not None and recover is None and status=='correct':recover=(i-last_hidden-1)*1000/fps
                counts[status]+=1
                trace.append(dict(scene=name,version=version,frame=i,truth=gt,hidden=hidden,output=a.box,err_px=err,status=status,state=a.state,zone=a.zone))
        finally:tracker.close()
        r=dict(scene=name,version=version,**counts,recover_ms=recover,p95_visible_error_px=round(float(np.percentile(errors,95)),2),p95_step_ms=round(float(np.percentile(times,95)),2))
        print(r);result.append(r)
    return result,trace

if __name__=='__main__':
    out=HERE/'results';out.mkdir(exist_ok=True);table=[];audit=[]
    for name,items,fps in [('legacy_tank',tank(),30)]+[('scale_'+str(s),scale_scene(s),25) for s in [8,20,31]]+[('decoy',scale_scene(8,True),25)]:
        r,t=score(name,list(items),fps);table+=r;audit+=t
    save(out/'tank_metrics.csv',table);save(out/'tank_audit.csv',audit)

    for old,new in zip(table[::2],table[1::2]):
        assert new['scene']==old['scene'] and new['version']=='V14'
        assert not new['off'] and not new['hidden_out'],new
        assert new['correct']>=old['correct'] and new['recover_ms'] is not None,new
        if new['scene']!='legacy_tank':
            assert new['correct']>=150 and new['hidden_hold']==25 and new['recover_ms']<=80,new
    print('Tank regression checks passed.')
