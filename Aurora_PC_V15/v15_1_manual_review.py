from pathlib import Path
from collections import Counter, defaultdict
import csv, sys, json
import cv2
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate
from identity_manager import Identity
OUT=HERE/'results'/'v15_1'/'manual_review'; OUT.mkdir(parents=True,exist_ok=True)

def box_iou(a,b):
    if not a or not b:return 0
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    aa=max(1,(a[2]-a[0])*(a[3]-a[1]));bb=max(1,(b[2]-b[0])*(b[3]-b[1]))
    return inter/max(1,aa+bb-inter)

def main():
    events={}
    trace=[]
    annotated=evaluate.engine.ROOT.parent/'数据集/目标追踪/MFT25/MFT25-train'
    for file in sorted((HERE/'cache').glob('*[0-9]_next_color.npz')):
        with np.load(file) as data:
            first=json.loads(str(data['meta']))['first']
        frames,rows,gt,links=evaluate.load(file)
        seq=file.stem.split('_')[0]
        for s,seed,target in evaluate.trials((frames,rows,gt,links)):
            m=Identity(1,40_000_000*s,frames[s],seed,'full')
            outputs={s:(tuple(seed[:4]),'SEED',seed[4],target)}
            prev=None
            for t in range(s+1,s+101):
                box,state,_=m.update(40_000_000*t,frames[t],rows[t])
                who=links[t].get(m.tid) if box else None
                outputs[t]=(box,state,m.tid,who)
                if who is not None:
                    if prev and prev[0]==m.tid and prev[1]==target and who!=target:
                        key=(seq,t,m.tid,target,who)
                        # Keep the reference to the complete replay, not a snapshot at t.
                        if key not in events:
                            events[key]=(s,prev[2],outputs,first,gt,links,[])
                        events[key][-1].append(s)
                    prev=(m.tid,who,t)
    idx=[]; tiles=[]; frame_count=0
    path=OUT/'review_18.mp4'
    video=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),6,(1280,720))
    assert video.isOpened()
    for n,((seq,t,tid,old,new),(s,prev,out,first,gt,links,windows)) in enumerate(events.items(),1):
        b=out[t][0]; ob=gt[t].get(old); nb=gt[t][new]
        def code(who):
            return 'O' if who==old else 'N' if who==new else '?' if who is None else 'X'
        def mark(j):
            if j not in out:return '-'
            if out[j][0] is None:return 'H'
            return code(out[j][3])
        def iou(a,b):return round(box_iou(a,b),5) if a and b else ''
        before=''.join(mark(j) for j in range(t-5,t))
        after=''.join(mark(j) for j in range(t,t+11))
        raw=''.join(code(links[j].get(tid)) for j in range(t,min(t+11,len(links))))
        assert after[0]==raw[0]=='N'
        tag=('new_3plus' if after.startswith('NNN') else 'cut_short' if '-' in after[:3] else
             'old_returns' if 'O' in after[1:6] else 'unresolved')
        idx.append([n,seq,s,t,tid,old,new,iou(b,nb),iou(b,ob),iou(ob,nb),first+t,t-prev,before,after,raw,tag,';'.join(map(str,windows)),round(frame_count/6,2)])
        panels=[]
        for j in range(max(0,min(t-10,prev-2)),min(t+11,len(links))):
            src=annotated/seq/'img1'/f'{first+j:06d}.jpg'
            im=cv2.imdecode(np.fromfile(src,np.uint8),cv2.IMREAD_COLOR)
            assert im.shape[:2]==(1080,1920)
            box,state,i,who=out.get(j,(None,'outside',None,None))
            trace.append([n,seq,j,first+j,j-t,state,i,who,links[j].get(tid),mark(j),iou(box,gt[j].get(old)),iou(box,gt[j].get(new)),iou(gt[j].get(old),gt[j].get(new))])
            im=cv2.resize(im,(1280,720),interpolation=cv2.INTER_AREA)
            records=[(gt[j].get(old),(0,210,255),'OLD '+str(old)),(gt[j].get(new),(255,220,0),'NEW '+str(new)),(box,(0,0,255),'OUT '+str(i))]
            for k,(r,color,text) in enumerate(records):
                if r:
                    x,y,u,v=np.rint(np.array(r[:4])*[1280/416,720/224,1280/416,720/224]).astype(int)
                    cv2.rectangle(im,(x,y),(u,v),color,2)
                    cv2.putText(im,text,(min(1170,max(0,x)),max(17,y-5) if k==0 else min(714,v+18*k)),cv2.FONT_HERSHEY_SIMPLEX,.56,color,2,cv2.LINE_AA)
            desc=f'{n:02d} {seq} F{first+j}  {j-t:+d}  {state}  GT={who}'
            cv2.rectangle(im,(0,0),(830,33),(15,15,15),-1)
            cv2.putText(im,desc,(7,24),cv2.FONT_HERSHEY_SIMPLEX,.72,(255,255,255) if j!=t else (0,235,255),2,cv2.LINE_AA)
            video.write(im);frame_count+=1
            if abs(j-t)<=1:
                panels.append(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA))
        row=np.hstack(panels);tiles.append(row)
        assert cv2.imwrite(str(OUT/f'event_{n:02d}_{seq}_{t:03d}.png'),row)
    video.release()
    cap=cv2.VideoCapture(str(path));count=0
    while cap.read()[0]:count+=1
    cap.release();assert count==frame_count and count>0
    for a in range(0,len(tiles),6):
        assert cv2.imwrite(str(OUT/f'contact_{a//6+1:02d}.jpg'),np.vstack(tiles[a:a+6]),[cv2.IMWRITE_JPEG_QUALITY,94])
    for fname,header,rows in [
        ('manual_review_index','index seq selection_offset frame_offset byte_track_id previous_gt new_gt out_iou_new out_iou_old gt_overlap source_frame gap_from_previous_match before5 event_and_next10 raw_track_next11 evidence selection_offsets clip_start_sec',idx),
        ('trace','index seq offset source_frame relative state track matched_gt event_track_gt code out_iou_old out_iou_new gt_overlap',trace)]:
        with (OUT/(fname+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
    with (OUT.parent/'hidden_same_id_switches.csv').open(encoding='utf-8-sig') as f:
        expected=Counter((r['seq'],int(r['selection_offset']),int(r['frame_offset']),int(r['byte_track_id']),int(r['previous_gt']),int(r['new_gt'])) for r in csv.DictReader(f))
    assert Counter((seq,s,t,i,old,new) for (seq,t,i,old,new),e in events.items() for s in e[-1])==expected
    assert all(any(r[0]==e[0] and r[4]==-e[11] and r[9]=='O' for r in trace) for e in idx)
    assert all(any(r[0]==e[0] and r[4]==1 and r[9]!='-' for r in trace) for e in idx)
    print('decoded',count,'frames',Counter(r[1] for r in idx),Counter(r[15] for r in idx))

if __name__=='__main__':main()
