"""Reproducible PC experiments. Run from repository root, outputs in sim/out/pcv1."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,csv,json,math
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from pc_pipeline_v1 import run,options,Patch

ROOT=Path('sim/out/pcv1')
GT=Path('../数据集/目标追踪/MFT25/MFT25-train/BT-001/gt/gt.txt')
SRC='sim/data/external/mft25_yolo_single/images/val/BT-001__%06d.jpg'


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def fish():
    from ultralytics import YOLO
    model=YOLO('sim/weights/mft25_3ep_best.pt')
    for e in ['off','classic']:
        run(options(['--source',SRC,'--first','1502','--max-frames','200','--point','1215,775',
                     '--device','0','--enhance',e,'--output-dir',str(ROOT/('fish_'+e))]),model)


def evaluate(folder):
    gt=defaultdict(dict)
    for line in GT.read_text(encoding='utf-8-sig').splitlines():
        f,i,x,y,w,h,valid,*_=map(float,line.split(','))
        if valid and 1502<=f<=1701:
            gt[int(f)-1501][int(i)]=(x,y,x+w,y+h)
    assert len(gt)==200
    boxes=defaultdict(dict)
    selected={}
    for r in rows(folder/'tracks.csv'):
        f=int(r['frame'])
        i=int(r['track_id'])
        boxes[f][i]=[float(r[k]) for k in ['x1','y1','x2','y2']]
        if int(r['selected']):
            selected[f]=i
    decisions=[]
    with (folder/'audit.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['source_frame','track','gt_matched','gt_target','verdict'])
        for f in range(1,201):
            ids=list(boxes[f]); truth=list(gt[f]); matches={}
            if ids and truth:
                a=np.array(list(boxes[f].values()))[:,None,:]
                b=np.array(list(gt[f].values()))[None,:,:]
                area=lambda z:np.prod(z[...,2:]-z[...,:2],axis=-1)
                inter=np.prod(np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])),axis=-1)
                iou=inter/(area(a)+area(b)-inter+1e-10)
                for i,j in zip(*linear_sum_assignment(np.where(iou>=.5,-1-iou/100,0))):
                    if iou[i,j]>=.5:
                        matches[ids[i]]=truth[j]
            found=matches.get(selected.get(f))
            if f==1:
                assert found==4,found
            if 4 not in truth:
                tag='absent_output' if f in selected else 'absent_silent'
            else:
                tag='silent' if f not in selected else 'unmatched' if found is None else 'correct' if found==4 else 'wrong'
            decisions.append(tag)
            writer.writerow([1501+f,selected.get(f),found,4,tag])
    return dict(Counter(decisions))


def truth(i):
    return (622+max(0,i-299),500,450<=i<480)


def synthetic():
    # Aquarium background, synthetic textured plate, simulated opaque obstacle and nearby distractor.
    source=ROOT/'test_fixture.mp4'
    cap=cv.VideoCapture('sim/data/underwater_pool/raw/45376_tropical_fish_in_aquarium.mp4')
    writer=cv.VideoWriter(str(source),cv.VideoWriter_fourcc(*'mp4v'),30,(1920,1080))
    assert writer.isOpened()
    try:
        for i in range(600):
            if i==0 or i*25//30!=(i-1)*25//30:
                ok,bg=cap.read()
                assert ok
            im=cv.resize(bg,(1920,1080))
            x,y,hidden=truth(i)
            for xx,yy,txt in [(x,y,'A7'),(1140-i//2,626,'B2')]:
                cv.rectangle(im,(xx,yy),(xx+139,yy+91),(45,70,180),-1)
                cv.rectangle(im,(xx+6,yy+6),(xx+133,yy+85),(200,224,215),4)
                cv.putText(im,txt,(xx+19,yy+67),0,2.25,(218,237,230),6,cv.LINE_AA)
            if hidden:
                cv.rectangle(im,(735,456),(969,613),(111,85,47),-1)
            cv.putText(im,'SIMULATION   /   '+('STATIC' if i<300 else 'OCCLUDED' if hidden else 'SLOW   30 px/s'),(48,1020),0,1.05,(240,230,220),3,cv.LINE_AA)
            writer.write(im)
    finally:
        cap.release();writer.release()
    run(options(['--source',str(source),'--roi','622,500,140,92','--output-dir',str(ROOT/'tank')]))


def evaluate_tank():
    frames=rows(ROOT/'tank/frames.csv')
    assert len(frames)==600
    err=[]; recovery=None; stats=Counter()
    for i,r in enumerate(frames):
        x,y,hidden=truth(i)
        group='static' if i<300 else 'slow'
        if hidden:
            stats['occluded_output' if r['cx'] else 'occluded_silent']+=1
        elif r['cx']:
            dist=math.dist([float(r['cx']),float(r['cy'])],[x+70,y+46])
            err.append(dist)
            stats[group+('_within_5px' if dist<=5 else '_outside_5px')]+=1
            if 480<=i and recovery is None and dist<=5:
                recovery=(i-480)/30
        else:
            stats[group+'_silent']+=1
    return dict(stats, recovery_s=recovery,p95_error_px=float(np.percentile(err,95)) if err else None)


def tests():
    gray=np.zeros((160,200),np.uint8)
    tile=np.random.default_rng(5).integers(0,255,(24,24),dtype=np.uint8)
    gray[50:74,60:84]=tile
    p=Patch(gray,(60,50,24,24))
    assert p.update(gray,30)[1]=='LOCK'
    gray[50:74,90:114]=tile
    assert p.update(gray,30)[1]=='SEARCH'
    for _ in range(60):
        assert p.update(gray*0,30)[0] is None
    assert p.update(gray,30)[1]=='RESELECT'
    try:
        Patch(gray*0,(60,50,24,24))
        raise AssertionError('flat template accepted')
    except ValueError:
        pass
    print('ROI tests passed')


def audit():
    results={}
    for name in ['fish_off','fish_classic','tank']:
        d=ROOT/name
        meta=json.loads((d/'summary.json').read_text())
        records=rows(d/'frames.csv')
        cap=cv.VideoCapture(str(d/'tracked.mp4'))
        count=0
        while True:
            ok,frame=cap.read()
            if not ok: break
            assert frame.shape[:2]==(1080,1920)
            count+=1
        cap.release()
        assert len(records)==count==meta['frames']
        assert all(int(r['frame'])==i+1 and int(r['range_valid'])==0 for i,r in enumerate(records))
        results[name]=evaluate_tank() if name=='tank' else evaluate(d)
        print(name,results[name])
    (ROOT/'audit.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tasks',nargs='+',choices=['tests','fish','synthetic','audit'])
    for task in parser.parse_args().tasks:
        globals()[task]()
