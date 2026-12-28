from engine import cv,np,FISH,TANK,fish_frame,HERE
from pipeline import enhance,Options,blank
from student import StudentV6
import json

def run():
    net=StudentV6(); results={}
    for kind in ('fish','tank'):
        src=cv.VideoCapture(TANK) if kind=='tank' else None
        errors={key:[] for key in ('cuda','k2','k4','k8')}
        cache={}
        for i in range(64):
            raw=fish_frame(FISH,i) if src is None else src.read()[1]
            ref=net(raw)
            for key,k in zip(errors,(1,2,4,8)):
                out,cache[key],updated=enhance(net,raw,Options(interval=k),cache.get(key) if i%k else None,blank())
                assert updated==(i%k==0)
                diff=cv.absdiff(ref,out)
                block=cv.resize(diff,(32,18),interpolation=cv.INTER_AREA)
                errors[key].append([np.mean(cv.mean(diff)[:3]),diff.max(),block.mean(axis=2).max()])
        if src:src.release()
        results[kind]={k:dict(mae=float(np.mean(m)),p95_frame_mae=float(np.percentile(m,95)),max_error=int(x.max()),peak_tile=float(z.max())) for k,v in errors.items() for m,x,z in [np.array(v).T]}
        assert results[kind]['cuda']['max_error']<=2
    print(results);(HERE/'tests'/'quality.json').write_text(json.dumps(results,indent=2))
    # Separate instrumented pass. CUDA events bound ordered work including scheduling contention.
    t=net.torch
    if net.dev.type=='cuda':
        samples=[]
        for i in range(65):
            raw=fish_frame(FISH,i)
            low=cv.cvtColor(cv.resize(raw,(480,272),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
            a,b,c=[t.cuda.Event(enable_timing=True) for j in range(3)]
            a.record(); r=net.compact(low,True); b.record(); out,d=net.rebuild_gpu(raw,r,None); c.record();c.synchronize()
            if i:samples.append([a.elapsed_time(b),b.elapsed_time(c)])
        data=dict(udcp_and_upload_ms=float(np.mean(samples,axis=0)[0]),rebuild_and_return_ms=float(np.mean(samples,axis=0)[1]))
        print(data);(HERE/'tests'/'gpu_stages.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':run()
