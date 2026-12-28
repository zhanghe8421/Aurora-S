"""Offline side-by-side recording. No device connection or synthetic depth."""
import csv
import json
from pathlib import Path
from collections import Counter
from fusion import Fusion, Config, HERE, cv, np

VIDEO = Path.home()/'WorkBuddy/2026-12-15-13-35-49/Simsonar_FishCounter_StereoOptic_Footage_GM_t4GEDSkY.mp4'
OUT = HERE/'simsonar'
OUT.mkdir(exist_ok=True)
W,H = 1260,1080

def frames():
    cap = cv.VideoCapture(str(VIDEO))
    try:
        for i in range(224):
            ok,im = cap.read()
            assert ok and im.shape[:2]==(H,2*W)
            yield i,round(cap.get(cv.CAP_PROP_POS_MSEC),3),im[:,:W],im[:,W:]
        assert not cap.read()[0]
    finally:
        cap.release()

def small(bgr):
    return cv.resize(cv.cvtColor(bgr,6),(315,270),interpolation=cv.INTER_AREA)

def foreground(g,bg):
    mask = (cv.subtract(bg,g)>35).astype('uint8')
    mask[:22] = mask[252:] = 0
    mask = cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,ids,stats,_ = cv.connectedComponentsWithStats(mask)
    if n<=1:
        return None,None
    k = np.argmax(stats[1:,4])+1
    x,y,w,h,area = map(int,stats[k])
    if area<850 or w<42 or w<1.15*h:
        return None,None
    return [4*x,4*y,4*(x+w),4*(y+h)],(ids==k).astype('uint8')

def iou(a,b):
    if a is None or b is None:
        return 0.
    area = lambda r: (r[2]-r[0])*(r[3]-r[1])
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return overlap/(area(a)+area(b)-overlap)

def corr(src,dst,x,y,sign):
    r = 14
    if x<r or y<r or x+r>=W or y+r>=H:
        return None
    patch = src[y-r:y+r+1,x-r:x+r+1]
    if patch.std()<6:
        return None
    x0,x1 = max(0,x-(210 if sign>0 else 25)-r),min(W,x+(25 if sign>0 else 210)+r+1)
    y0,y1 = max(0,y-40-r),min(H,y+40+r+1)
    score = cv.matchTemplate(dst[y0:y1,x0:x1],patch,cv.TM_CCOEFF_NORMED)
    _,peak,_,(u,v) = cv.minMaxLoc(score)
    if peak<.80:
        return None
    score[max(v-8,0):v+9,max(u-8,0):u+9] = -1
    if peak-score.max()<.045:
        return None
    return x0+u+r,y0+v+r,round(peak,3)

def matches(l,r,ml,mr):
    if ml is None or mr is None:
        return []
    l,r = (cv.cvtColor(b,6) for b in (l,r))
    mask = cv.resize(ml,(W,H),interpolation=cv.INTER_NEAREST)
    points = cv.goodFeaturesToTrack(l,65,.005,18,mask=mask,blockSize=7)
    found = []
    for x,y in ([] if points is None else points[:,0].astype(int).tolist()):
        f = corr(l,r,x,y,1)
        if not f:
            continue
        u,v,c = f
        if not mr[v//4,u//4]:
            continue
        rev = corr(r,l,u,v,-1)
        if rev and (rev[0]-x)**2+(rev[1]-y)**2<=4:
            found.append([x,y,u,v,x-u,y-v,c])
    if len(found)<3:
        return found
    dif = np.array(found)[:,4:6]
    dev = abs(dif-np.median(dif,axis=0))
    keep = (dev<=np.maximum([8,3],3*np.median(dev,axis=0))).all(axis=1)
    return [p for p,ok in zip(found,keep) if ok]

def analyze():
    bg = np.median(np.stack([[small(l),small(r)] for i,t,l,r in frames() if i%4==0]),axis=0).astype('uint8')
    data = []
    for i,t,l,r in frames():
        a,ml = foreground(small(l),bg[0]); b,mr = foreground(small(r),bg[1])
        pts = matches(l,r,ml,mr)
        good = bool(len(pts)>=4 and np.ptp([p[0] for p in pts])>=45)
        data.append(dict(frame=i,ms=t,left=a,right=b,points=pts,good=good,
                         dx=float(np.median([p[4] for p in pts])) if good else None,
                         dy=float(np.median([p[5] for p in pts])) if good else None))
    assert all(a['ms']<b['ms'] for a,b in zip(data,data[1:]))
    (OUT/'matches.json').write_text(json.dumps(data))
    print('paired masks',sum(bool(d['left'] and d['right']) for d in data),'good',sum(d['good'] for d in data),flush=True)
    cfg = Config(mode='fish',spatial=False)
    for eye in ['left','right']:
        worker = Fusion(30)
        selected = set()
        try:
            for i,t,l,r in frames():
                im = l if eye=='left' else r
                d = data[i]
                if i==100:
                    worker.clear()
                a = worker.step((round(t*1e6),cv.cvtColor(im,cv.COLOR_BGR2RGB),None,None),cfg)
                row = max(a.rows,key=lambda x:iou(x,d[eye]),default=None)
                click = False
                if i//100 not in selected and i<200 and iou(row,d[eye])>.35:
                    x,y,u,v = row[:4];cx,cy = (x+u)/2,(y+v)/2
                    if sum(z[0]<=int(cx)<z[2] and z[1]<=int(cy)<z[3] for z in a.rows)==1:
                        worker.select(a,(cx,cy,cx,cy));selected.add(i//100);click=True
                d[eye+'_v14'] = dict(rows=a.rows,box=a.box,state=a.state,zone=a.zone,tid=a.tid,selected=click)
        finally:
            worker.close()
        print(eye,'tracks',sum(bool(d[eye+'_v14']['rows']) for d in data),'click',[d['frame'] for d in data if d[eye+'_v14']['selected']],Counter(d[eye+'_v14']['zone'] for d in data),flush=True)
    (OUT/'replay.json').write_text(json.dumps(data))
    with (OUT/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f);w.writerow('frame0 ms fg_L fg_R n_match pass dx_px dy_px tracks_L tracks_R id_L id_R zone_L zone_R'.split())
        for d in data:
            a,b = d['left_v14'],d['right_v14']
            w.writerow([d['frame'],d['ms'],int(bool(d['left'])),int(bool(d['right'])),len(d['points']),int(d['good']),d['dx'],d['dy'],len(a['rows']),len(b['rows']),a['tid'],b['tid'],a['zone'],b['zone']])

if __name__=='__main__':
    analyze()
