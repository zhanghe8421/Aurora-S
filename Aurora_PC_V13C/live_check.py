"""Instrumented live smoke test; no pictures or video are saved."""
from stream import Session,Config,now
import csv,time,json
import numpy as np

def pick(a):
    # Look for a textured patch near the principal point, not a semantic object.
    h,w=a.raw.shape[:2]
    regions=[]
    for y in range(h//4,3*h//4,12):
        for x in range(w//3,2*w//3,12):
            sd=a.raw[y-12:y+12,x-16:x+16].astype(float).std(axis=(0,1)).mean()
            regions.append((min(sd,30)-.16*np.hypot(x-w/2,y-h/3),(x-16,y-12,x+16,y+12)))
    return max(regions)[1]

def run():
    s=Session('192.168.11.1',tag='LIVE_CHECK');print(s.path,flush=True)
    goal=75
    def wait(cfg,n):
        t0=now();prev=None; frames=[]
        while len(frames)<n:
            if s.stop.is_set() or now()-t0>100:raise RuntimeError(s.error or s.message)
            current,*_=s.view()
            if current and current[0].cfg==cfg and current[0].ts!=prev:
                prev=current[0].ts;frames.append(current[0])
            time.sleep(.004)
        return frames
    try:
        first=wait(Config(),12)[-1];xy=pick(first)
        print('selected test patch',xy,first.raw.shape,flush=True)
        s.change(Config(),('select',first,xy,s.epoch))
        for cfg in [Config(),Config('roi',True),Config('fish',True),Config('fish'),Config()]:
            if cfg!=s.cfg: s.change(cfg)
            keep=wait(cfg,goal if cfg.mode=='fish' or cfg.udcp or s.counts['processed']<30 else 12)
            print(cfg,len(keep),keep[-1].state,s.tip,flush=True)
            if cfg.mode=='roi' and cfg.udcp: assert keep[-1].tid==1, 'lost selection during enhancement'
            if cfg.mode=='fish': assert s.counts['processed'] and all(k.tid is None and not k.m['valid'] for k in keep)
        assert keep[-1].zone=='HOLD' and keep[-1].tid is None
    finally:
        s.shutdown();s.worker.join()
    rows=list(csv.DictReader((s.path/'frames.csv').open(encoding='utf-8-sig')))
    assert all(int(b['ts_ns'])>int(a['ts_ns']) for a,b in zip(rows,rows[1:]))
    report={'note':'自动框选局部纹理，非物体身份或绝对距离真值。按各段最后 50 个处理结果统计，未计切换和首次加载。','xyxy':xy}
    for mode in ['roi','fish']:
        for enhanced in ['0','1']:
            group=[r for r in rows if r['mode']==mode and r['udcp']==enhanced and (mode=='fish' or r['selected'])][-50:]
            if len(group)<2:raise AssertionError(f'no valid test segment: {mode}/{enhanced}')
            def interval(k):return float(group[-1][k])-float(group[0][k])
            z=[float(r['z_m']) for r in group if r['valid']=='1']
            report[mode+'_'+enhanced]=dict(n=len(group),hz=round((len(group)-1)/interval('arrival_s'),2),
                p95_ms=round(float(np.percentile([float(r['process_ms']) for r in group],95)),2),
                lock=sum(r['state']=='LOCK' for r in group),valid=len(z),z_median_m=round(float(np.median(z)),4) if z else None,
                track_boxes=sum(int(r['tracks']) for r in group),updates=sum(int(r['updated']) for r in group))
    text=json.dumps(report,ensure_ascii=False,indent=2);print(text);(s.path/'checks.json').write_text(text,encoding='utf-8')

if __name__=='__main__':run()
