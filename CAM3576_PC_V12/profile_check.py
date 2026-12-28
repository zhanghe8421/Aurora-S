import csv, json, time, subprocess, psutil
from engine import Engine, HERE, TANK, FISH, Options, cv, np
import pc_v1_check as check

def run():
    out=HERE/'tests'
    s=Engine(out/'runs')
    proc=psutil.Process()
    results={}
    for name,parallel,k,compact in [('raw',0,0,1),('legacy',0,1,0),('serial',0,1,1),('cpu1',1,1,1),('par1',1,1,1),('par2',1,2,1),('par4',1,4,1),('input',0,1,1),('tank_raw',0,0,1),('tank_1',0,1,1),('tank_4',0,4,1)]:
        fish=not name.startswith('tank')
        try:
            s.options=Options(bool(parallel),k or 1,bool(compact),name not in ('cpu1','serial'))
            s.enh=bool(k)
            s.load(FISH if fish else TANK,'fish' if fish else 'roi',not fish,name=='input')
            if fish:s.select((1215,775,1215,775),s.raw,s.rows)
            assert s.state=='LOCK'
            s.record()
            gpu=subprocess.Popen(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits','-lms','500'],stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
            ms=[]
            try:
                proc.cpu_percent(); start=time.perf_counter()
                for i in range(199):
                    assert s.next_frame()
                    ms.append(s.timings.copy())
                s.finish()
                wall=time.perf_counter()-start
                cpu=proc.cpu_percent()/psutil.cpu_count()
            finally:
                gpu.terminate(); data=gpu.communicate()[0].decode().strip().splitlines()
            d=s.last_saved
            with (d/'timings.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,ms[0].keys()); w.writeheader();w.writerows(ms)
            rows=check.rows(d/'frames.csv')
            assert len(rows)==200 and all(int(r['source_frame'])==i+1 for i,r in enumerate(rows))
            cap=cv.VideoCapture(str(d/'tracked.mp4')); n=0
            while True:
                ok,fr=cap.read()
                if not ok:break
                assert fr.shape==(1080,1920,3);n+=1
            cap.release(); assert n==200
            verdict=check.evaluate(d) if fish else {'lock':sum(r['state']=='LOCK' for r in rows)}
            if name not in ('raw','input','tank_raw'):
                ref=d.parent/results['raw' if fish else 'tank_raw']['folder']
                assert (d/'tracks.csv').read_bytes()==(ref/'tracks.csv').read_bytes()
                if fish: assert (d/'audit.csv').read_bytes()==(ref/'audit.csv').read_bytes()
            def stats(x):return [round(float(f),3) for f in (np.mean(x),np.median(x),np.percentile(x,95),max(x))]
            metrics={key:stats([m[key] for m in ms]) for key in ms[0]}
            gpurows=[list(map(int,r.split(','))) for r in data if len(r.split(','))==2 and all(a.strip().isdigit() for a in r.split(','))]
            results[name]=dict(folder=d.name,fps=round(199/wall,2),verdict=verdict,metrics=metrics,updates=sum(m['update'] for m in ms),cpu=round(cpu,1),rss_mb=round(proc.memory_info().rss/2**20),gpu=np.mean(gpurows,axis=0).round(1).tolist() if gpurows else [])
            print(name,results[name]['fps'],verdict,flush=True)
            (out/'profile.json').write_text(json.dumps(results,indent=2))
            with (out/'profile.csv').open('w',newline='') as f:
                w=csv.writer(f); w.writerow(['mode','fps','stage','mean','p50','p95','max'])
                for key,res in results.items():
                    for stage,values in res['metrics'].items(): w.writerow([key,res['fps'],stage,*values])
        finally:s.close()
if __name__=='__main__':run()
