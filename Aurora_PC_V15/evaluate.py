"""Frozen ByteTrack comparison. Only this scorer reads identity annotations."""
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter_ns
import csv,json,sys,importlib.util
import numpy as np
from scipy.optimize import linear_sum_assignment
from fusion import HERE,engine
from identity_manager import Identity,geom

spec=importlib.util.spec_from_file_location('baseline13',HERE.parent/'Aurora_PC_V13D/fusion.py')
base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
# Bind the legacy helpers explicitly: fusion already imported the current reliability module.
legacy_spec=importlib.util.spec_from_file_location('legacy_rel',base.HERE/'reliability.py')
legacy_rel=importlib.util.module_from_spec(legacy_spec)
sys.modules[legacy_spec.name]=legacy_rel
legacy_spec.loader.exec_module(legacy_rel)
base.FlowAssist,base.Spatial,base.Approach=legacy_rel.FlowAssist,legacy_rel.Spatial,legacy_rel.Approach


def labels(meta):
    path=engine.ROOT.parent/'数据集/目标追踪/MFT25/MFT25-train'/meta['seq']/'gt/gt.txt'
    gt=defaultdict(dict)
    for l in path.read_text(encoding='utf-8-sig').splitlines():
        f,i,x,y,w,h,valid,*_=map(float,l.split(','));t=int(f)-meta['first']
        if valid and 0<=t<200:gt[t][int(i)]=(x*416/1920,y*224/1080,(x+w)*416/1920,(y+h)*224/1080)
    assert len(gt)==200
    return gt

def match(rows,gt):
    if not rows or not gt:return {}
    a=np.array(rows)[:,None,:4];b=np.array(list(gt.values()))[None,:,:]
    area=lambda z:np.prod(z[...,2:]-z[...,:2],axis=-1)
    inter=np.prod(np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])),axis=-1)
    iou=inter/(area(a)+area(b)-inter+1e-9)
    return {rows[i][4]:list(gt)[j] for i,j in zip(*linear_sum_assignment(np.where(iou>=.5,-1-iou/100,0))) if iou[i,j]>=.5}

def load(path):
    with np.load(path) as d:
        meta=json.loads(str(d['meta']));rows=json.loads(str(d['tracks']));frames=d['frames']
    gt=labels(meta);links=[match(rr,gt[t]) for t,rr in enumerate(rows)]
    return frames,rows,gt,links

def trials(data):
    frames,rows,gt,links=data
    for s in (0,50,99):
        for row in rows[s]:
            target=links[s].get(row[4]);x,y,*_=geom(row)
            if target is None or sum(r[0]<=int(x)<r[2] and r[1]<=int(y)<r[3] for r in rows[s])!=1:continue
            yield s,row,target

def evaluate(data,mode,task,log):
    frames,rows,gt,links=data
    stats=Counter();durations=[];times=[]
    baseline=base.Fusion(25)
    try:
        for s,row,target in trials(data):
            stats['tasks']+=1;stats['first_break_sum']+=100
            baseline.clear();baseline.tid=row[4];baseline.state='LOCK'
            manager=Identity(1,40000000*s,frames[s],row,mode)
            prev=target;run=longest=0;early=True;gap=0;event=None;next_event=s;last_id=row[4]
            for t in range(s+1,s+101):
                ts=40000000*t;start=perf_counter_ns()
                if mode=='baseline':
                    box,_=baseline.locate(ts,None,rows[t]);state=baseline.state;i=baseline.tid;reason=state
                else:
                    box,state,_=manager.update(ts,frames[t],rows[t]);i=manager.tid;reason=manager.reason
                times.append((perf_counter_ns()-start)/1e6)
                found=links[t].get(i) if box else None
                visible=target in gt[t]; available=target in links[t].values()
                tag=('absent_out' if box else 'absent_hold') if not visible else ('pause' if not box else 'unmatched' if found is None else 'ok' if found==target else 'wrong')
                stats[tag]+=1
                if visible:stats['n']+=1
                if found is not None and visible:
                    stats['switches']+=int(found!=prev);prev=found
                if box and i!=last_id:stats['cross_'+tag]+=1;last_id=i
                if early and tag!='ok':stats['first_break_sum']-=s+101-t;early=False
                run=run+1 if tag=='ok' else 0;longest=max(longest,run)
                if manager.rejected:stats['rejected']+=1
                if visible and available and not box:stats['held_available']+=1
                if visible and available and manager.ranks and mode!='baseline' and manager.miss is not None:
                    stats['rank_n']+=1
                    for k in (1,3):stats['top'+str(k)]+=int(any(links[t].get(j)==target for j,c in manager.ranks[:k]))
                # Event defined entirely by GT and frozen tracks, not by the algorithm's own pauses.
                if visible and available and gap>=1 and t<=s+91 and t>=next_event and all(target in gt[q] for q in range(t,t+10)):
                    stats['events']+=1;event=t;next_event=t+10
                gap=gap+1 if visible and not available else 0
                if event is not None:
                    if tag=='ok':stats['recovered']+=1;durations.append((t-event)*40);event=None
                    elif t>=event+9:event=None
                log.writerow([task,mode,s,target,t,row[4],i if box else '',found,tag,state,reason,manager.ranks])
            stats['longest_sum']+=longest
    finally:baseline.close()
    return stats,durations,times

def save(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,list(rows[0]));w.writeheader();w.writerows(rows)

def run(variant):
    dest=HERE/'results'/variant;dest.mkdir(exist_ok=True,parents=True)
    metrics=[];det=[];agg=defaultdict(Counter);times=defaultdict(list);delay=defaultdict(list)
    def result(seq,mode,c,d,ms):
        fields='tasks n ok wrong unmatched pause absent_out absent_hold switches events recovered cross_ok cross_wrong cross_unmatched cross_absent_out rejected held_available rank_n top1 top3'.split()
        r=dict(seq=seq,mode=mode,**{k:c[k] for k in fields})
        r.update({k+'_pct':round(100*c[k]/c['n'],3) if c['n'] else '' for k in ['ok','wrong','pause','unmatched']})
        r.update(mean_recovery_ms=round(float(np.mean(d)),2) if d else '',identity_p95_ms=round(float(np.percentile(ms,95)),4) if ms else '',
                 first_run_frames=round(c['first_break_sum']/c['tasks'],2) if c['tasks'] else '',max_run_mean=round(c['longest_sum']/c['tasks'],2) if c['tasks'] else '')
        assert r['n']==sum(r[k] for k in ['ok','wrong','unmatched','pause'])
        metrics.append(r)
        if mode in ('baseline','full') or seq=='ALL':print(seq,mode,*[r[k] for k in fields[:6]],r['cross_ok'],r['cross_wrong'],r['events'],r['recovered'])
    with (dest/'audit.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        log=csv.writer(fp);log.writerow('seq mode start_offset gt_target frame_offset start_id output_id matched_gt verdict state reason ranking'.split())
        paths=sorted((HERE/'cache').glob('*[0-9]_' + variant + '.npz'));assert len(paths)==4
        for file in paths:
            data=load(file);frames,rows,gt,links=data;seq=file.stem.split('_')[0]
            det.append(dict(seq=seq,frames=len(frames),empty=sum(not r for r in rows),gt=sum(map(len,gt.values())),tracks=sum(map(len,rows)),matched=sum(map(len,links))))
            print(det[-1]);
            for mode in ('baseline','same','fast','loose','full'):
                c,d,ms=evaluate(data,mode,seq,log);agg[mode]+=c;times[mode]+=ms;delay[mode]+=d;result(seq,mode,c,d,ms)
    for m,c in agg.items():result('ALL',m,c,delay[m],times[m])
    assert len(set((r['tasks'],r['n'],r['events']) for r in metrics if r['seq']=='ALL'))==1
    save(dest/'metrics.csv',metrics);save(dest/'input.csv',det)
if __name__=='__main__':
    for v in sys.argv[1:] or ['raw','clahe','color','next_color','next_raw']:run(v)
