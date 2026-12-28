from pathlib import Path
from collections import Counter, defaultdict, deque
import csv, sys, json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate
from identity_manager import Identity

variant='next_color'; out=HERE/'results'/'v15_1'; out.mkdir(parents=True,exist_ok=True)
summary=defaultdict(Counter); windows=[]; taxonomy=Counter(); pool=Counter(); examples=[]
with (out/'candidate_audit.csv').open('w',newline='',encoding='utf-8-sig') as fp:
    w=csv.writer(fp); w.writerow(['seq','start_offset','target_gt','frame','target_visible','target_candidate_available','num_detections','candidate_top1_gt','candidate_top3_gt','target_rank','target_cost','pool_top1_gt','pool_top3_gt','manager_output_gt','hidden_same_id_switch','decision','reason'])
    for file in sorted((HERE/'cache').glob('*[0-9]_next_color.npz')):
        data=evaluate.load(file); frames, rows, gt, links=data; seq=file.stem.split('_')[0]
        for s, seed, target in evaluate.trials(data):
            m=Identity(1,40_000_000*s,frames[s],seed,'full'); hist=defaultdict(lambda:deque(maxlen=3)); last_seen={}; taskkey=(seq,s,target); prev_out=None
            for t in range(s+1,s+101):
                box,state,_=m.update(40_000_000*t,frames[t],rows[t]); visible=target in gt[t]; avail=target in links[t].values()
                ranked=m.ranks; tid_by_cost=[(i,c) for i,c in ranked]
                for i,c in ranked: hist[i].append(float(c)); last_seen[i]=t
                pooled=sorted(((float(np.mean(v)),i) for i,v in hist.items() if v and t-last_seen.get(i,-999)<=3),key=lambda z:z[0])
                target_rank=next((j+1 for j,(i,c) in enumerate(tid_by_cost) if links[t].get(i)==target),None)
                p1=bool(pooled and links[t].get(pooled[0][1])==target)
                p3=any(links[t].get(i)==target for c,i in pooled[:3])
                top1=bool(tid_by_cost and links[t].get(tid_by_cost[0][0])==target)
                top3=any(links[t].get(i)==target for i,c in tid_by_cost[:3])
                outgt=links[t].get(m.tid) if box else None
                hidden_swap=False
                if box and outgt is not None:
                    hidden_swap=bool(prev_out and prev_out[0]==m.tid and prev_out[1]==target and outgt!=target)
                    if hidden_swap: taxonomy['hidden_same_id_switches']+=1
                    prev_out=(m.tid,outgt)
                if visible:
                    if not avail: taxonomy['detector_or_tracker_no_target_track']+=1
                    elif not box and not ranked: taxonomy['track_available_no_ranked_candidate']+=1
                    elif not box and m.rejected: taxonomy['candidate_rejected']+=1
                    elif not box: taxonomy['candidate_present_manager_held']+=1
                    elif outgt!=target: taxonomy['wrong_or_unmatched_output']+=1
                    else: taxonomy['correct_output']+=1
                if m.miss is not None and visible and avail:
                    pool['eligible_frames']+=1; pool['target_in_top1']+=top1;pool['target_in_top3']+=top3;pool['temporal_top1']+=p1;pool['temporal_top3']+=p3
                    if target_rank is not None:pool['target_ranked_frames']+=1
                w.writerow([seq,s,target,t,int(visible),int(avail),len(rows[t]),int(top1),int(top3),target_rank,
                            next((c for i,c in tid_by_cost if links[t].get(i)==target),''),int(p1),int(p3),outgt or '',int(hidden_swap),state,m.reason])
            # Per-task metrics summarized separately using logged frame rows would be more expensive; keep task audit.
            windows.append((seq,s,target))

metrics=[['metric','value'],['sequences',4],['selection_windows',len(windows)]]
for k,v in sorted(taxonomy.items()): metrics.append([k,v])
for k,v in sorted(pool.items()): metrics.append([k,v])
with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as fp: csv.writer(fp).writerows(metrics)
print('windows',len(windows),'taxonomy',dict(taxonomy),'candidate_pool',dict(pool))
if pool['eligible_frames']:
 print('frame-level Top1 current/temporal',round(pool['target_in_top1']/pool['eligible_frames'],4),round(pool['temporal_top1']/pool['eligible_frames'],4),'Top3',round(pool['target_in_top3']/pool['eligible_frames'],4),round(pool['temporal_top3']/pool['eligible_frames'],4))
