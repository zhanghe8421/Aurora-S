"""Offline regression using existing V1 frame-level evaluation, never writing to V1."""
import json,sys,time,csv
from engine import Engine,Guard,ROOT,TANK,FISH,HERE,cv
import pc_v1_check as v1

def check():
    guard = Guard()
    def zone(x):return guard.update((x-4,42,x+4,58) if x else None,100,100,44,82)
    assert [zone(x) for x in [50,95,86,84,84,84,50,50,50,None]]==['CENTER','STRONG','STRONG','STRONG','STRONG','WEAK','WEAK','WEAK','CENTER','HOLD']
    s=Engine(HERE/'tests')
    stats={}
    try:
        for name,src,mode,n in [('tank',TANK,'roi',600),('fish',FISH,'fish',200)]:
            s.load(src,mode)
            s.select((622,500,762,592) if name=='tank' else (1215,775,1215,775),s.raw,s.rows)
            assert s.state=='LOCK'
            start=time.perf_counter()
            s.record()
            while s.next_frame(): pass
            dt=time.perf_counter()-start
            d=s.last_saved
            cap=cv.VideoCapture(str(d/'tracked.mp4'))
            count=0
            while True:
                ok,im=cap.read()
                if not ok:break
                assert im.shape==(1080,1920,3)
                count+=1
            cap.release()
            frames=v1.rows(d/'frames.csv')
            assert n==count==len(frames)==json.loads((d/'summary.json').read_text())['frames']
            assert all(int(r['source_frame'])==i+1 and r['range_valid']=='0' and (r['state']=='LOCK')==(r['zone']!='HOLD') for i,r in enumerate(frames))
            if name=='tank':
                v1.ROOT=d.parent
                original=v1.rows
                v1.rows=lambda _:frames
                try: verdict=v1.evaluate_tank()
                finally: v1.rows=original
                assert verdict['static_within_5px']==300 and verdict['occluded_silent']==30
            else:
                verdict=v1.evaluate(d)
            stats[name]=dict(frames=n,folder=d.name,seconds_after_first_frame=round(dt,3),verdict=verdict)
            print(name,stats[name],flush=True)
    finally:s.close()
    (HERE/'tests'/'regression.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
if __name__=='__main__':check()

