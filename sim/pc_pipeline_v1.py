"""PC only. Offline video -> optional B/G dark channel -> detector + ByteTrack / selected patch."""
import argparse
import csv
import json
import math
from pathlib import Path
from time import perf_counter as clock

import cv2 as cv
import numpy as np


class DarkChannel:
    """Experimental CPU prior. No RKNN weights. Estimate ambient light at reduced size."""
    def __init__(self):
        self.light = None

    def __call__(self, frame):
        h, w = frame.shape[:2]
        im = cv.resize(frame, (480, max(1, round(h*480/w))), interpolation=cv.INTER_AREA).astype(np.float32)
        kernel = np.ones((9, 9), np.uint8)
        dark = cv.erode(np.minimum(im[:,:,0], im[:,:,1]), kernel)
        n = max(1, dark.size // 1000)
        idx = np.argpartition(dark.ravel(), -n)[-n:]
        a = np.maximum(24., np.median(im.reshape(-1, 3)[idx], axis=0))
        self.light = a if self.light is None else .9*self.light + .1*a
        a = self.light
        ratio = np.minimum(im[:,:,0]/a[0], im[:,:,1]/a[1])
        t = np.maximum(.48, 1 - .82*cv.erode(ratio, kernel))
        gain = cv.resize(.55 + .45/cv.GaussianBlur(t, (13,13), 3), (w,h))
        return np.clip((frame-a)*gain[:,:,None]+a, 0, 255).astype(np.uint8)


class Patch:
    """Keep the first template fixed. Reject flat or ambiguous matches."""
    def __init__(self, gray, box):
        x,y,w,h = box
        if min(x,y)<0 or min(w,h)<12 or x+w>gray.shape[1] or y+h>gray.shape[0]:
            raise ValueError('Invalid ROI. Use x,y,width,height inside frame, at least 12x12.')
        self.ref = gray[y:y+h,x:x+w].copy()
        if self.ref.std()<7:
            raise ValueError('ROI is too uniform. Select a textured part of the target.')
        self.x, self.y = x,y
        self.miss = 0
        self.candidate = None

    def update(self, gray, fps):
        h,w = self.ref.shape
        if self.miss >= 2*fps:
            return None, 'RESELECT', 0.
        radius = min(180, max(36, max(h,w)//2) + 5*self.miss)
        x,y = max(0,self.x-radius),max(0,self.y-radius)
        crop = gray[y:self.y+h+radius,x:self.x+w+radius]
        scores = cv.matchTemplate(crop, self.ref, cv.TM_CCOEFF_NORMED)
        _,peak,_,(u,v) = cv.minMaxLoc(scores)
        scores[max(0,v-h//3):v+h//3+1,max(0,u-w//3):u+w//3+1] = -1
        if peak < .68 or peak - scores.max() < .06:
            self.miss += 1
            self.candidate = None
            return None, 'SEARCH', peak
        pos = x+u,y+v
        if self.miss and (self.candidate is None or math.dist(self.candidate,pos)>12):
            self.candidate = pos
            self.miss += 1
            return None, 'CONFIRM', peak
        self.x,self.y = pos
        self.miss, self.candidate = 0,None
        return (self.x,self.y,self.x+w,self.y+h), 'LOCK', peak


def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True, help='Video path or numbered image pattern e.g. clip_%%06d.jpg')
    p.add_argument('--first',type=int,default=1,help='First image number for image patterns')
    p.add_argument('--fps',type=float,default=25, help='FPS of image sequences')
    p.add_argument('--model',default='sim/weights/mft25_3ep_best.pt')
    p.add_argument('--tracker',default='src/tracker/bytetrack.yaml')
    p.add_argument('--output-dir',default='sim/out/pc_pipeline_v1')
    p.add_argument('--conf',type=float,default=.1)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--device',default='')
    p.add_argument('--max-frames',type=int,default=0)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--enhance',choices=['off','classic'],default='off')
    p.add_argument('--class-id',type=int,help='Optional detector class filter')
    g=p.add_mutually_exclusive_group()
    g.add_argument('--roi',help='First-frame x,y,width,height or pick for mouse selection. No detector required.')
    g.add_argument('--lock-id',type=int,help='Select one ByteTrack ID')
    g.add_argument('--point',help='Select the unique track containing x,y on first frame')
    if (a:=p.parse_args(argv)).max_frames<0 or a.warmup<0 or not 0<a.conf<=1:
        p.error('invalid frame count or confidence')
    return a


def select_roi(gray, image, spec):
    if spec=='pick':
        scale=min(1., 1200/image.shape[1], 700/image.shape[0])
        preview=cv.resize(image,None,fx=scale,fy=scale)
        try:
            r=cv.selectROI('Select object - ENTER confirms',preview,False,False)
        finally:
            cv.destroyAllWindows()
        box=tuple(round(z/scale) for z in r)
    else:
        box=tuple(map(int,spec.split(',')))
    return Patch(gray,box),box


def run(a,model=None):
    source=a.source
    sequence='%' in source and not Path(source).is_file()
    if not sequence and not Path(source).is_file():
        raise FileNotFoundError(source)
    if not a.roi:
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker
        from common import load_tracker_cfg
        cfg=load_tracker_cfg(a.tracker)
        if cfg.tracker_type!='bytetrack':
            raise ValueError('Expected ByteTrack YAML')
        if model is None:
            if not Path(a.model).is_file():
                raise FileNotFoundError(a.model)
            model=YOLO(a.model)
    cap=None if sequence else cv.VideoCapture(source)
    writer=None
    patch=None
    enhancer=DarkChannel() if a.enhance=='classic' else None
    selected=a.lock_id
    out=Path(a.output_dir)
    n=0
    trace=[]
    ids=set()
    init_box=None
    lost=0
    was_locked=False
    confirmations=0
    try:
        fps=a.fps if sequence else cap.get(cv.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps<=0:
            raise ValueError('Cannot open video or invalid frame rate')
        if not a.roi:
            tracker=BYTETracker(args=cfg,frame_rate=round(fps))
        out.mkdir(exist_ok=True,parents=True)
        if any((out/file).exists() for file in ['tracked.mp4','summary.json','frames.csv','tracks.csv']):
            raise FileExistsError('Use a fresh --output-dir to preserve previous results')
        with (out/'tracks.csv').open('w',newline='',encoding='utf-8-sig') as ft, (out/'frames.csv').open('w',newline='',encoding='utf-8-sig') as ff:
            tr,fr=csv.writer(ft),csv.writer(ff)
            tr.writerow('frame,track_id,class_id,score,x1,y1,x2,y2,selected'.split(','))
            fr.writerow('frame,time_s,det_count,track_count,selected_id,state,cx,cy,range_valid,enhance_ms,detect_ms,track_ms,total_ms'.split(','))
            start=clock()
            while not a.max_frames or n<a.max_frames:
                t0=clock()
                if sequence:
                    path=Path(source % (a.first+n))
                    if not path.is_file() and n and not a.max_frames:
                        break
                    frame=cv.imdecode(np.fromfile(path,np.uint8), cv.IMREAD_COLOR)
                else:
                    ok,frame=cap.read()
                    if not ok:
                        break
                if frame is None:
                    raise ValueError('Invalid image')
                if not n:
                    h,w=frame.shape[:2]
                    if h%2 or w%2:
                        raise ValueError('MP4 requires even frame dimensions')
                    writer=cv.VideoWriter(str(out/'tracked.mp4'),cv.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                    if not writer.isOpened():
                        raise RuntimeError('Output video failed to open')
                if frame.shape[:2]!=(h,w):
                    raise ValueError('Resolution changed during playback')
                t1=clock()
                im=enhancer(frame) if enhancer else frame
                t2=clock()
                center=('','')
                if a.roi:
                    t3=t2
                    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
                    if patch is None:
                        patch,init_box=select_roi(gray,im,a.roi)
                        selected=1
                    box,state,score=patch.update(gray,fps)
                    tracks=[] if box is None else [(*box,1,score,-1)]
                    nd=0
                else:
                    det=model.predict(im,conf=a.conf,imgsz=a.imgsz,device=a.device or None,verbose=False,
                                      classes=None if a.class_id is None else [a.class_id])[0].boxes.cpu().numpy()
                    t3=clock()
                    nd=len(det)
                    tracks=tracker.update(det,im)
                    if n==0 and a.point:
                        x,y=map(float,a.point.split(','))
                        hits=[int(r[4]) for r in tracks if r[0]<=x<=r[2] and r[1]<=y<=r[3]]
                        if len(hits)!=1:
                            raise ValueError('Point must identify exactly one confirmed track')
                        selected=hits[0]
                    state='MULTI'
                    if selected is not None:
                        present=any(int(r[4])==selected for r in tracks)
                        if lost>=2*fps:
                            state='RESELECT'
                        elif not present:
                            state='SEARCH'
                            confirmations=0
                            lost+=1
                        elif was_locked and lost and confirmations<2:
                            state='CONFIRM'
                            confirmations+=1
                            lost+=1
                        else:
                            state='LOCK'
                            lost=0
                            was_locked=True
                t4=clock()
                for row in tracks:
                    x,y,r,b=map(float,row[:4])
                    tid,score,cls=int(row[4]),float(row[5]),int(row[6])
                    ids.add(tid)
                    active=tid==selected and state=='LOCK'
                    tr.writerow([n+1,tid,cls,score,x,y,r,b,int(active)])
                    color=(30,225,255) if active else (154,232,83)
                    thick=4 if active else 2
                    cv.rectangle(im,(round(x),round(y)),(round(r),round(b)),color,thick)
                    label=('ROI' if a.roi else f'#{tid}')+f' {score:.2f}'
                    cv.putText(im,label,(max(0,int(x)),max(18,int(y)-5)),0,.55,(5,16,23),4,cv.LINE_AA)
                    cv.putText(im,label,(max(0,int(x)),max(18,int(y)-5)),0,.55,color,1,cv.LINE_AA)
                    if active:
                        center=((x+r)/2,(y+b)/2)
                        cv.drawMarker(im,tuple(map(round,center)),color,cv.MARKER_CROSS,20,3)
                label=('ROI' if a.roi else 'YOLO + ByteTrack') + f'  |  {a.enhance}  |  {n/fps:.2f}s  |  {state}  {selected or ""}'
                scale=min(.8,w/1030)
                cv.rectangle(im,(0,0),(min(w,int(len(label)*scale*21)),int(scale*42)+10),(37,27,16),-1)
                cv.putText(im,label,(10,int(scale*32)+3),0,scale,(240,241,240),2,cv.LINE_AA)
                writer.write(im)
                ms=[1000*d for d in (t2-t1,t3-t2,t4-t3,clock()-t0)]
                fr.writerow([n+1,n/fps,nd,len(tracks),selected,state,*center,0,*ms])
                trace.append([nd,len(tracks),int(state=='LOCK'),*ms])
                n+=1
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
    elapsed=clock()-start
    if not n:
        raise RuntimeError('No frames decoded')
    values=np.asarray(trace)
    stats=dict(options=vars(a),frames=n,resolution=[w,h],source_fps=fps,initial_roi=init_box,
               selected_id=selected,unique_ids=len(ids),detections=int(values[:,0].sum()),
               track_observations=int(values[:,1].sum()),lock_output_frames=int(values[:,2].sum()),
               device='CPU' if a.roi else str(model.predictor.device),wall_fps=n/elapsed,
               p95_ms_excluding_warmup=dict(zip(['enhance','detect','track','frame'],np.percentile(values[a.warmup:,3:],95,axis=0))) if n>a.warmup else None,
               range_valid=False,scope='PC offline only. LOCK is output availability, not identity correctness.')
    (out/'summary.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(out,n,stats['lock_output_frames'],round(stats['wall_fps'],2))
    return stats


if __name__=='__main__':
    run(options())

