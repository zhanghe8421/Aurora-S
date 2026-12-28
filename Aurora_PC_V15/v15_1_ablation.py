"""V15.1 offline ablation: candidate retention windows and ranking rules.

This is a diagnostic only. It does not alter Identity.update() or the default
tracking path. Candidate ground truth is evaluated against frozen ByteTrack
outputs and MFT25 annotations.
"""
from pathlib import Path
from collections import defaultdict, deque, Counter
import csv, json, math, sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate
from identity_manager import Identity

VARIANT='next_color'
OUT=HERE/'results'/'v15_1'
OUT.mkdir(parents=True, exist_ok=True)
WINDOWS=(1,2,3,5)
METHODS=('current','mean','median','decay')


def score_candidate(hist, now, window, method):
    vals=[(tt,c) for tt,c in hist if now-tt < window]
    if not vals:
        return None
    costs=np.asarray([c for _,c in vals], dtype=float)
    if method=='current': return float(costs[-1])
    if method=='mean': return float(costs.mean())
    if method=='median': return float(np.median(costs))
    # Exponential time decay: current observation has weight 1.
    weights=np.asarray([math.exp(-0.70*(now-tt)) for tt,_ in vals], dtype=float)
    return float((costs*weights).sum()/max(weights.sum(),1e-9))


def main():
    counts=defaultdict(Counter)
    hidden=[]
    task_count=0
    paired_rows=[]
    strata=defaultdict(Counter)
    for file in sorted((HERE/'cache').glob('*[0-9]_'+VARIANT+'.npz')):
        frames, rows, gt, links=evaluate.load(file)
        seq=file.stem.split('_')[0]
        for s, seed, target in evaluate.trials((frames,rows,gt,links)):
            task_count += 1
            m=Identity(1,40_000_000*s,frames[s],seed,'full')
            histories=defaultdict(list)
            prev_out=None
            for t in range(s+1,s+101):
                box,state,_=m.update(40_000_000*t,frames[t],rows[t])
                # Record current-frame candidate costs for the diagnostic pool.
                current={i:float(c) for i,c in m.ranks}
                for i,c in current.items():
                    histories[i].append((t,c))
                    if len(histories[i])>8: histories[i]=histories[i][-8:]
                visible=target in gt[t]
                available=target in links[t].values()
                out_gt=links[t].get(m.tid) if box else None
                if box and out_gt is not None:
                    if prev_out and prev_out[0]==m.tid and prev_out[1]==target and out_gt!=target:
                        hidden.append([seq,s,target,t,m.tid,prev_out[1],out_gt,state,m.reason])
                    prev_out=(m.tid,out_gt)
                # Candidate pool is recent history intersected with tracks present now.
                # Score all currently active IDs, including those outside manager Top-3.
                if m.miss is not None and visible and available:
                    active={r[4]:float(r[5]) for r in rows[t]}
                    pair={}
                    for window in WINDOWS:
                        for method in METHODS:
                            scored=[]
                            for i,c in active.items():
                                z=score_candidate(histories[i],t,window,method)
                                if z is not None: scored.append((z,c,i))
                            scored.sort(key=lambda z:(z[0],z[1],z[2]))
                            key=f'w{window}_{method}'
                            counts[key]['eligible']+=1
                            group=strata[(window,method,state)]
                            group['n']+=1
                            target_by_i=lambda i: links[t].get(i)==target
                            if key in ('w1_current','w5_current','w5_mean'):
                                ids=[z[2] for z in scored[:3]]
                                pair[key]=(int(bool(ids) and target_by_i(ids[0])),int(any(map(target_by_i,ids))))
                                if key=='w5_mean':
                                    age=t-histories[ids[0]][-1][0] if ids else None
                                    winner=ids[0] if ids else None
                            counts[key]['top1']+=int(bool(scored) and target_by_i(scored[0][2]))
                            counts[key]['top3']+=int(any(target_by_i(z[2]) for z in scored[:3]))
                            rank=next((j+1 for j,z in enumerate(scored) if target_by_i(z[2])),None)
                            group['top1']+=int(rank==1)
                            group['top3']+=int(rank is not None and rank<=3)
                            if rank is not None:
                                counts[key]['ranked']+=1
                                counts[key]['rank_sum']+=rank
                                counts[key]['rank_le3']+=int(rank<=3)
                    paired_rows.append([seq,s,target,t,state,*pair['w1_current'],*pair['w5_current'],*pair['w5_mean'],winner,age])
    with (OUT/'paired_rank.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.writer(fp)
        w.writerow(['seq','selection_offset','gt','frame_offset','state','base1','base3','last1','last3','avg1','avg3','winner','score_age'])
        w.writerows(paired_rows)
    with (OUT/'by_state.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.writer(fp);w.writerow(['window','method','state','n','top1','top3','pct1','pct3'])
        for window in WINDOWS:
            for method in METHODS:
                by={k:v for (a,b,k),v in strata.items() if a==window and b==method}
                assert set(by)=={'CONFIRM','SEARCH','RESELECT'}
                by['ACTIVE']=by['CONFIRM']+by['SEARCH']
                for k,v in by.items():
                    w.writerow([window,method,k,v['n'],v['top1'],v['top3'],round(100*v['top1']/v['n'],3),round(100*v['top3']/v['n'],3)])
    fields=['window','method','eligible','top1','top1_pct','top3','top3_pct','ranked','ranked_pct','mean_rank']
    with (OUT/'candidate_ablation.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=fields);w.writeheader()
        for window in WINDOWS:
            for method in METHODS:
                c=counts[f'w{window}_{method}']; n=c['eligible']; r=c['ranked']
                w.writerow(dict(window=window,method=method,eligible=n,top1=c['top1'],top1_pct=round(100*c['top1']/n,3) if n else '',top3=c['top3'],top3_pct=round(100*c['top3']/n,3) if n else '',ranked=r,ranked_pct=round(100*r/n,3) if n else '',mean_rank=round(c['rank_sum']/r,3) if r else ''))
    with (OUT/'hidden_same_id_switches.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.writer(fp);w.writerow(['seq','selection_offset','selected_gt','frame_offset','byte_track_id','previous_gt','new_gt','state','reason'])
        w.writerows(hidden)
    print('tasks',task_count,'hidden_same_id_events',len(hidden))
    for window in WINDOWS:
        for method in METHODS:
            c=counts[f'w{window}_{method}']; n=c['eligible'];
            print(window,method,'eligible',n,'top1',round(c['top1']/n,4) if n else None,'top3',round(c['top3']/n,4) if n else None,'mean_rank',round(c['rank_sum']/c['ranked'],3) if c['ranked'] else None)

if __name__=='__main__': main()



