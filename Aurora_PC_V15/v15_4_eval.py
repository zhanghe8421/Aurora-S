"""PC-only fixed-input comparison. No device connection and no trajectory annotations in tracker."""
from math import dist, sin
from time import perf_counter
import csv,json
from collections import Counter
from fusion import AB,HERE,Fusion,Config,cv,np,engine,depth_roi,geometry
from tank_eval import tank,scale_scene,save
from v15_4_tank import TankFusion
from v15_4_console import preview

OUT=HERE/'results/v15_4'
OUT.mkdir(parents=True,exist_ok=True)


def tank_scene(kind,seed=54):
    cap=cv.VideoCapture(str(engine.ROOT/'sim/data/underwater_pool/raw/45376_tropical_fish_in_aquarium.mp4'))
    rng=np.random.default_rng(seed)
    tile=cv.resize(rng.integers(30,221,(6,8),dtype=np.uint8),(28,22),interpolation=cv.INTER_NEAREST)
    cv.putText(tile,'R',(4,17),0,.55,255,1,cv.LINE_AA)
    try:
        for i in range(120):
            ok,im=cap.read();assert ok
            g=cv.cvtColor(cv.resize(im,(416,224),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
            x,y=140,96
            if kind in ('slow_copy','slow','stop','turn'):
                x+=round(1.1*(min(i,46) if kind=='stop' else (i if kind!='turn' or i<46 else 92-i)))
                y+=round(3*sin(i/18))
            if kind=='jump' and i>=53:x+=30
            hidden=38<=i<53 or (kind=='gone' and i>=38)
            if kind=='still':hidden=False
            if not hidden:g[y:y+22,x:x+28]=tile
            if kind in ('still_copy','slow_copy','gone') and i>=16:
                dx=36 if seed==54 else 49
                g[y:y+22,x+dx:x+dx+28]=tile
            g=np.clip(cv.GaussianBlur(g,(3,3),.6).astype(float)*(1+.12*sin(i/12))+rng.normal(0,4,g.shape),0,255).astype(np.uint8)
            yield g,(x,y,x+28,y+22),hidden
    finally:cap.release()


def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)


def compare(name,items,fps,trace):
    results=[];pairs=[]
    for cls,version in [(Fusion,'V15'),(TankFusion,'V15.4')]:
        f=cls(fps);cfg=Config();counts=Counter();times=[];errors=[];recover=None;last=None;frames=[]
        try:
            for i,(gray,gt,hidden) in enumerate(items):
                start=perf_counter();a=f.step((round(i*1e9/fps),gray,None,None),cfg)
                if not i:
                    f.select(a,tuple(round(v) for v in gt));continue
                times.append(1000*(perf_counter()-start));err=None
                if hidden:
                    last=i;status='hidden_out' if a.box else 'hidden_hold'
                elif not a.box:status='hold'
                else:
                    err=dist(center(gt),center(a.box));errors.append(err)
                    status='correct' if err<=5 else 'off'
                    if last is not None and recover is None and status=='correct':recover=round((i-last-1)*1000/fps,2)
                counts[status]+=1
                if not a.box:assert a.zone=='HOLD' and not a.m['valid']
                trace.append(dict(scene=name,version=version,frame=i,ts_ns=a.ts,gt=gt,hidden=hidden,output=a.box,error_px=err,status=status,state=a.state,zone=a.zone,method=a.m['method']))
                if name in ('still_copy','slow_copy','gone','turn'):
                    frame=cv.cvtColor(gray,cv.COLOR_GRAY2BGR)
                    if not hidden:cv.rectangle(frame,gt[:2],gt[2:],(255,175,40),2)
                    if a.box:cv.rectangle(frame,a.box[:2],a.box[2:],(0,230,100) if status=='correct' else (0,30,255),1)
                    cv.rectangle(frame,(0,0),(416,49),(30,26,24),-1)
                    cv.putText(frame,f'{version}  {name}  #{i}   {a.state}',(8,19),0,.52,(255,255,255),1,cv.LINE_AA)
                    cv.putText(frame,'SYNTHETIC TARGET    '+status,(8,40),0,.47,(130,220,255),1,cv.LINE_AA)
                    frames.append(frame)
        finally:f.close()
        r=dict(scene=name,version=version,fps_source=fps,frames=len(items)-1,visible=len(items)-1-counts['hidden_hold']-counts['hidden_out'],**{k:counts[k] for k in ('correct','off','hold','hidden_out','hidden_hold')},recover_ms=recover,p95_output_error_px=round(float(np.percentile(errors,95)),2) if errors else None,p95_step_ms=round(float(np.percentile(times,95)),2))
        results.append(r);pairs.append(frames)
    print(name,[(r['correct'],r['off'],r['hold'],r['hidden_out'],r['recover_ms']) for r in results],flush=True)
    return results,[np.hstack(pair) for pair in zip(*pairs)]


def replay():
    rows=[];summary=[]
    for run in sorted((AB/'runs').glob('20261221_090*_TARGET_LIVE')):
        meta=json.loads((run/'session.json').read_text('utf-8-sig'));cal=meta['calibration']
        with (run/'points.csv').open(encoding='utf-8-sig') as fp:points=list(csv.DictReader(fp))
        with np.load(run/'depth_only.npz') as d:
            zs,ts=d['z'],d['ts_ns']
            assert len(points)==len(zs)==len(ts)==90
            for p,z,t in zip(points,zs,ts):
                u,v=int(p['u']),int(p['v']);assert int(t)==int(p['ts_ns'])
                raw=geometry.measure(z,cal,(u,v));assert raw['valid']==(p['valid']=='True')
                box=(u-10,v-10,u+10,v+10);m=depth_roi(z,cal,box)
                if raw['valid']:assert abs(raw['z_m']-float(p['z_m']))<1e-6
                rows.append(dict(run=run.name,ts_ns=int(t),u=u,v=v,point_valid=int(raw['valid']),point_z=raw.get('z_m'),window_valid=int(m['valid']),window_z=m.get('z_m'),valid_points=sum(pt['status']!='bad' for pt in m['points']),reason=m['reason']))
            subset=rows[-90:];summary.append(dict(run=run.name,n=90,point_valid=sum(r['point_valid'] for r in subset),window_valid=sum(r['window_valid'] for r in subset),reference_m=meta.get('reference_m'),reasons=dict(Counter(r['reason'] for r in subset if r['reason']))))
    assert len(summary)==2
    save(OUT/'depth_replay.csv',rows);print(summary,flush=True)
    (OUT/'depth_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')


def run():
    replay();table=[];trace=[];video=OUT/'compare.mp4'
    writer=cv.VideoWriter(str(video),cv.VideoWriter_fourcc(*'mp4v'),15,(832,224));assert writer.isOpened()
    try:
        scenes=[('legacy_tank',tank(),30)]+[('scale_'+str(s),scale_scene(s),25) for s in [8,20,31]]+[('decoy',scale_scene(8,True),25)]
        scenes+=[(k,tank_scene(k),15) for k in ('still','slow','still_copy','slow_copy','gone','stop','turn','jump')]
        scenes+=[(k+'_49',tank_scene(k,77),15) for k in ('still_copy','slow_copy','gone')]
        for name,source,fps in scenes:
            rows,frames=compare(name,list(source),fps,trace);table+=rows
            for img in frames:writer.write(img)
    finally:writer.release()
    save(OUT/'metrics.csv',table);save(OUT/'frames.csv',trace)
    cap=cv.VideoCapture(str(video));n=0
    while cap.read()[0]:n+=1
    cap.release();assert n==476
    for old,new in zip(table[::2],table[1::2]):
        assert new['off']==0 and not new['hidden_out'],new
        if new['scene'] not in ('jump','turn','stop'):assert new['correct']>=old['correct'],new
    print('Regression gates and 476-frame video decode OK')

if __name__=='__main__':run()
