"""Fixed source frames, point, detector and evaluator; inference and MP4+CSV, not GUI."""
import json,time
from engine import Engine,FISH,HERE,cv
import pc_v1_check as v1

def audit():
    s=Engine(HERE/'tests'/'paired')
    results={}
    try:
        for name,display,net in [('raw',False,False),('display',True,False),('input',True,True)]:
            s.enh=display
            s.load(FISH,'fish',detect_v6=net)
            s.select((1215,775,1215,775),s.raw,s.rows)
            assert s.state=='LOCK'
            s.record()
            t0=time.perf_counter()
            while s.next_frame():pass
            elapsed=time.perf_counter()-t0
            d=s.last_saved
            rows=v1.rows(d/'frames.csv')
            assert len(rows)==200 and all(int(r['source_frame'])==i+1 and r['detector_input']==('V6' if net else 'RAW') and r['display_mode']==('V6' if display else 'RAW') for i,r in enumerate(rows))
            cap=cv.VideoCapture(str(d/'tracked.mp4'))
            n=0
            while True:
                ok,frame=cap.read()
                if not ok:break
                assert frame.shape==(1080,1920,3)
                n+=1
            cap.release()
            assert n==200
            verdict=v1.evaluate(d)
            assert sum(verdict.values())==n
            results[name]=dict(frames=n,seconds=round(elapsed,3),fps_ex_first=round((n-1)/elapsed,2),folder=d.name,verdict=verdict)
            if name=='display':
                assert verdict==results['raw']['verdict']
                assert (d/'audit.csv').read_bytes()==(d.parent/results['raw']['folder']/'audit.csv').read_bytes()
            print(name,results[name],flush=True)
            (HERE/'tests'/'paired.json').write_text(json.dumps(results,indent=2))
    finally:s.close()
if __name__=='__main__':audit()
