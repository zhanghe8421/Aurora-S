from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_16.data import *
from v15_17.smart import Smart,Bridge
from v15_11.evaluate import observe
from concurrent.futures import ProcessPoolExecutor

def job(s):
    cv.setNumThreads(1);m,sel,ts,frames,live=load(s);tr=Smart(extended=s['group']=='negative');key=s['key']
    try:tr.select(*sel)
    except ValueError as err:return [dict(trial=s['trial'],key=key,error=str(err))]
    for i in range(20):
        tr.update(ts[i],*frames[i])
        if tr.state!='PREVIEW':break
    off=i+1
    rows=[]
    for q in tr.options:
        model=q['tr'];chosen=model is tr.model;cue=m['events'][1]['frame'];end=m['events'][2]['frame']
        if not chosen and s['batch']!='F':continue
        model=Bridge(extended=tr.extended);model.select(*sel[:3],q['box']);off=0
        a,o=observe(model,frames[off:],ts[off:],m['selection'],cue-off,s['proxy']-1-off,s['confirmed']-off,s['group']=='negative')
        rows.append(dict(trial=s['trial'],key=key,selected=chosen,box=q['box'],roi=model.roi,rank=q['rank'],quality=model.selection['quality'],retained=model.retained,ref=model.ref is not None,cores=model.selection['cores'],status=a['status'],lock=sum(t['state']=='LOCK' for t in o[cue-off:end-off]),n=end-cue,can=sum(t['candidate'] is not None for t in o[cue-off:end-off]),risk=a['risk']))
    return rows or [dict(trial=s['trial'],key=key,error='preview')]
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=[]
        for rr in pool.map(job,cohort()+old.inputs()):
            results.extend(rr);print(rr[0]['key'],[(a.get('selected'),a.get('status'),a.get('lock'),a.get('error')) for a in rr],flush=True)
            (ROOT/'results/v15_17').mkdir(exist_ok=True);(ROOT/'results/v15_17/pilot2.json').write_text(json.dumps(results))
