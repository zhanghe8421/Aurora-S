"""Local video comparison; optical flow is an external consistency check, not truth."""
import ast
from data import *
from v15_16.evaluate import OLD,NEW,TARGETS,hashes
from v15_9.video import font,encode
from PIL import Image, ImageDraw
from itertools import groupby


def readcsv(name):return list(old.v.records.rows(OUT/(name+'.csv')))

def point(a):
    x,y,r,b=ast.literal_eval(a['box']);return np.array([(x+r)/2,(y+b)/2])

def flow(frames,rows,lo,hi):
    # Independent, forward/backward sparse motion for the missing interval.
    # No track coordinates after the last pre-loss frame are fed to LK.
    g,z=frames[lo-1];x,y,r,b=ast.literal_eval(rows[lo-1]['box']);depth=float(rows[lo-1]['depth'])
    mask=np.zeros_like(g);mask[y:b,x:r]=(np.abs(z[y:b,x:r]-depth)<.035).astype('uint8')
    pts=cv.goodFeaturesToTrack(g,60,.01,2,mask=mask,blockSize=3)
    if pts is None:return 0,None,None
    original=pts.copy();errs=[];params=dict(winSize=(11,11),maxLevel=1)
    for i in range(lo,hi):
        now=frames[i][0];nxt,ok,_=cv.calcOpticalFlowPyrLK(g,now,pts,None,**params)
        back,ok2,_=cv.calcOpticalFlowPyrLK(now,g,nxt,None,**params)
        keep=ok.ravel().astype(bool)&ok2.ravel().astype(bool)&(np.linalg.norm(back-pts,axis=2).ravel()<.8)
        pts=nxt[keep];original=original[keep];g=now
        if len(pts)<3 or not rows[i]['box']:return len(pts),None,None
        predicted=point(rows[lo-1])+np.median((pts-original)[:,0,:],axis=0)
        errs.append(np.linalg.norm(predicted-point(rows[i])))
    return len(pts),round(float(np.median(errs)),2),round(float(max(errs)),2)


def render(s,data):
    m,sel,ts,frames,live=load(s);key=s['key'];t=(ts-ts[0])*1e-9
    both=[[r for r in data if r['trial']==s['trial'] and r['method']==tag] for tag in [OLD,NEW]]
    for rr in both:assert len(rr)==len(ts) and all(int(a['ts_ns'])==t and int(a['frame'])==i+1 for i,(a,t) in enumerate(zip(rr,ts)))
    gaps=[]
    for missing,indices in groupby(range(len(ts)),lambda i:both[0][i]['action']=='1' and not both[0][i]['box']):
        if not missing:continue
        segment=list(indices);lo=segment[0];hi=segment[-1]+1;count,med,peak=flow(frames,both[1],lo,hi)
        gaps.append(dict(case=key,start=lo+1,last=hi,restored=hi+1,seconds=round(float(t[hi]-t[lo]),3),reason=both[0][lo]['reason'],
                         frames=hi-lo,new_lock=sum(bool(r['box']) for r in both[1][lo:hi]),flow_points=count,median_px=med,max_px=peak))
    start=max(0,gaps[0]['start']-15);end=min(len(ts),gaps[-1]['restored']+15)
    images=np.memmap(ROOT/s['path']/'frames.bgr',mode='r',dtype='u1',shape=(len(ts),224,416,3))
    desc={'F04':'上下移动','F06':'偏框往返','F07':'缓慢转动','F11':'接近边界'}[key]
    def paint(i,im):
        j=i+start;pic=Image.new('RGB',(1280,650),'#0b2131');d=ImageDraw.Draw(pic)
        d.text((20,10),f"{key}   {desc}   /   原始实拍同帧回放       第 {j+1} 帧    ·    {t[j]:.2f} s    ·    约 1/3 速",font=font(23),fill='white')
        for k,rr in enumerate(both):
            a=rr[j];l=16+k*632;col='#70e6c1' if a['box'] else '#ffac73'
            state='锁定' if a['box'] else '暂停'
            if a['bridge']:state='新接续';col='#72d6ff'
            elif a['witness']:state='原备用区'
            z=f"D7 {float(a['candidate'])/10:.1f} cm" if a['candidate'] else '距离暂缓'
            d.text((l,54),f"{a['method']}    {state}    {a['zone']}    {z}",font=font(20),fill=col)
            crop=Image.fromarray(im[:148,115:317,::-1]).resize((606,444),Image.Resampling.NEAREST);pic.paste(crop,(l,96))
            if a['box']:
                x,y,r,b=ast.literal_eval(a['box']);assert 115<=x<r<=317 and 0<=y<b<=148
                d.rectangle((l+3*(x-115),96+3*y,l+3*(r-115)-1,96+3*b-1),outline=col,width=3)
            else:d.rectangle((l,96,l+605,539),outline=col,width=3)
            for n,q in enumerate(rr[start:end]):
                color='#72d6ff' if q['bridge'] else '#70e6c1' if q['box'] else '#ffac73'
                d.rectangle((l+606*n//(end-start),554,l+606*(n+1)//(end-start)-1,570),fill=color)
            u=l+606*(i+.5)/(end-start);d.line((u,549,u,577),fill='white',width=3)
        d.text((20,593),'同位置放大 3 倍。蓝：新接续  /  绿：原有路径  /  橙：暂停。锁定不等于已核实身份。',font=font(20),fill='#d6e7eb')
        if j+1==gaps[0]['start']:pic.save(OUT/(key+'.png'))
        return np.asarray(pic)[:,:,::-1].copy()
    info=encode(OUT/(key+'.mp4'),(1280,650),round((end-start-1)/(t[end-1]-t[start])/3,3),images[start:end],paint)
    print(key,info,gaps,flush=True);return gaps

if __name__=='__main__':
    cv.setNumThreads(1);rows=readcsv('frames');assert len(rows)==37208
    allgaps=[]
    for s in cohort():
        if s['key'] in TARGETS:allgaps.extend(render(s,rows))
    write('gaps',allgaps)
