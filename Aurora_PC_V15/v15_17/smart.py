"""V15.17: foreground normalization and causal preview. No case IDs or future frames."""
from dataclasses import dataclass
from math import hypot
import numpy as np
import cv2 as cv
from v15_16.bridge import Bridge
from v15_6b.recovery import Estimate



@dataclass(frozen=True)
class Surface:
    center: tuple
    bounds: tuple
    depth: float
    pixels: int
    boxes: tuple


def segment(gray,z,request):
    """Point (x,y) or half-open coarse rectangle. Never snap a click to another island."""
    if z is None or gray.ndim!=2 or gray.shape!=z.shape or gray.dtype!=np.uint8:
        raise ValueError('aligned_gray_depth_required')
    H,W=gray.shape
    if len(request)==2:
        x,y=map(int,request)
        if not (0<=x<W and 0<=y<H):raise ValueError('outside')
        roi=None;radius=3
    elif len(request)==4:
        l,t,r,b=roi=tuple(map(int,request));x=(l+r)//2;y=(t+b)//2
        if min(l,t)<0 or min(r-l,b-t)<18 or r>W or b>H:raise ValueError('invalid_box')
        radius=min(10,min(r-l,b-t)//4)
    else:raise ValueError('point_or_rectangle_required')
    valid=np.isfinite(z)&(z>=.25)&(z<=3.)
    local=np.s_[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]
    if not roi and not valid[y,x]:raise ValueError('invalid_click_depth')
    vals=z[local][valid[local]]
    if vals.size<.32*valid[local].size:raise ValueError('sparse_depth')
    depth=float(np.median(vals));band=lambda d:max(.035,.1*d)
    if (np.mean(abs(vals-depth)<=band(depth))<.72 or
            (valid[y,x] and abs(z[y,x]-depth)>band(depth))):raise ValueError('mixed_depth')
    # Re-estimate the dominant surface; a one-pixel depth bridge cannot join two targets.
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3))
    for _ in range(4):
        region=(valid&(abs(z-depth)<=band(depth))).astype('uint8')
        region=cv.morphologyEx(region,cv.MORPH_OPEN,kernel)
        _,labels,stats,centers=cv.connectedComponentsWithStats(region,8)
        votes=np.bincount(labels[local].ravel());votes[0]=0
        j=int(votes.argmax())
        if not j or votes[j]<.30*region[local].size:raise ValueError('no_surface')
        if not roi and labels[y,x]!=j:raise ValueError('click_not_inside')
        if roi:
            parts=np.bincount(labels[t:b,l:r].ravel());count=int(parts[j]);parts[0]=parts[j]=0
            if parts.max()>=.45*count:raise ValueError('multiple_objects')
            if count<.20*(r-l)*(b-t) or count<.36*stats[j,4]:raise ValueError('too_little_overlap')
        surface=labels==j
        new=float(np.median(z[surface]))
        if abs(depth-new)<.0001:break
        depth=new
    l0,t0,w,h,area=map(int,stats[j]);cx,cy=map(int,np.rint(centers[j]+.5))
    if (min(l0,t0)<=0 or l0+w>=W or t0+h>=H or min(w,h)<18 or max(w,h)>2*min(w,h)
            or area<.52*w*h or not surface[cy,cx] or (roi and not (l<=cx<r and t<=cy<b))):
        raise ValueError('unbounded_surface')
    # Median coordinates reduce the effect of a thin protrusion or a few
    # missing depth pixels. Use the raw in-band pixels within this island.
    raw=(valid & (abs(z-new)<=band(new)) & (cv.dilate(surface.astype('uint8'),kernel)>0))
    yy,xx=np.where(raw)
    cx,cy=round(float(np.median(xx))+.5),round(float(np.median(yy))+.5)
    if not surface[cy,cx] or (roi and not (l<=cx<r and t<=cy<b)):raise ValueError('uncertain_center')
    # Quantize a surface-centred box instead of inheriting the mouse corners.
    half=max(9,round(min(w,h)/2));boxes=[]
    for a,bh in [(half,half),(round(half*.86),round(half*.86)),(round(w*.60),round(h*.60))]:
        box=cx-a,cy-bh,cx+a,cy+bh
        if min(a,bh)<9 or min(box[:2])<0 or box[2]>W or box[3]>H or box in boxes:continue
        boxes.append(box)
    if not boxes or gray[surface].std()<6:raise ValueError('weak_texture')
    return Surface((cx,cy),(l0,t0,l0+w,t0+h),new,area,tuple(boxes))


def plan(gray,z,request):
    """Do not expand intentional tight manual crops. A click never takes this path."""
    try:
        obj=segment(gray,z,request)
    except ValueError as exc:
        if len(request)!=4 or str(exc)!='unbounded_surface':raise
        # The depth plane can extend beyond an explicitly selected sub-region.
        # In that case use ONLY the original, adequately supported manual crop.
        x,y,r,b=map(int,request);local=z[y:b,x:r];valid=local[(local>=.25)&(local<=3)]
        if not len(valid):raise
        d=float(np.median(valid));n=int((abs(local-d)<=max(.035,.1*d)).sum())
        if n<.72*local.size or gray[y:b,x:r].std()<6:raise
        obj=Surface(((x+r)//2,(y+b)//2),(x,y,r,b),d,n,((x,y,r,b),))
        return obj,True,obj.boxes
    if len(request)==4:
        x,y,r,b=map(int,request);d=obj.depth
        local=z[y:b,x:r];values=local[(local>=.25)&(local<=3.)]
        manual=float(np.median(values))
        on=np.mean(abs(local-manual)<=max(.035,.1*manual)) if abs(manual-d)<=max(.035,.1*d) else 0.
        if on>=.68 and (r-x)*(b-y)<=1.32*obj.pixels:return obj,True,((x,y,r,b),)
    return obj,False,obj.boxes


class Smart:
    """Validate several frozen candidates during the first N observations.
    No output until commit. A single bounded preview; no post-loss template switches.
    """
    def __init__(self,*,extended=False,preview=10):
        if not isinstance(preview,int) or not 6<=preview<=20:raise ValueError('preview too short')
        self.extended=extended;self.preview=preview;self.state='IDLE';self.diag={}

    def select(self,ts_ns,gray,z,request):
        self.state='IDLE';self.model=None;self.diag={};self.options=[];self.selection={}
        self.ts=int(ts_ns);self.steps=0
        self.surface=None;self.boxes=();self.precise=False
        self.surface,self.precise,self.boxes=plan(gray,z,request)
        for box in self.boxes:
            tr=Bridge(extended=self.extended)
            try:tr.select(self.ts,gray,z,box)
            except ValueError:continue
            if abs(tr.anchor-self.surface.depth)>max(.035,.10*self.surface.depth):continue
            if any((tr.roi,tr.retained,tr.selection['action'])==(q['tr'].roi,q['tr'].retained,q['tr'].selection['action']) for q in self.options):continue
            self.options.append(dict(tr=tr,box=box,measurements=[]))
        if not self.options:raise ValueError('no_usable_template')
        self.state='PREVIEW';return self.surface

    @property
    def cooldown_until(self):
        return self.model.cooldown_until if self.model is not None else 0

    def _rank(self,q):
        a=q['measurements'][-self.preview:];tr=q['tr'];p=tr.selection
        if len(a)!=self.preview or any(e.state!='LOCK' or e.depth_m is None for e in a[-4:]):return None
        good=[e for e in a if e.state=='LOCK' and e.depth_m is not None]
        if len(good)<.8*len(a):return None
        z=np.array([e.depth_m for e in good]);xy=np.array([[(x+r)/2,(y+b)/2] for x,y,r,b in (e.box for e in good)])
        span=float(np.linalg.norm(xy-((tr.roi[0]+tr.roi[2])/2,(tr.roi[1]+tr.roi[3])/2),axis=1).max());mad=float(np.median(abs(z-np.median(z))))
        if span>max(4, .20*min(tr.w,tr.h)) or mad>.012 or abs(float(np.median(z))-self.surface.depth)>max(.05,.15*self.surface.depth):return None
        cx,cy=self.surface.center;x,y,r,b=tr.roi
        shift=0 if self.precise else hypot((x+r)/2-cx,(y+b)/2-cy)
        return round(.35*float(np.median([e.score for e in good]))+.32*p['quality']/100+.2*len(good)/len(a)+.10*(tr.ref is not None)+.03*(p['recovery_check']=='ready')-.012*span-3*mad-.02*shift,6)

    def envelope(self,box):
        """Project the seed surface separately from the texture box, for display only.
        Do not crop to the image: out-of-frame risk matters to the observer.
        """
        if not box or not self.model:return None
        x,y,r,b=box;l,t,u,v=self.selection['selected'];left,top,right,bottom=self.surface.bounds
        sx=(r-x)/(u-l);sy=(b-y)/(v-t)
        return (min(x,round(x+(left-l)*sx)),min(y,round(y+(top-t)*sy)),
                max(r,round(x+(right-l)*sx)),max(b,round(y+(bottom-t)*sy)))

    def update(self,ts_ns,g,z):
        if self.state=='IDLE':raise RuntimeError('select first')
        t=int(ts_ns)
        if t<=self.ts:raise ValueError('non-increasing time')
        gap=t-self.ts;self.ts=t
        if self.model is not None:
            e=self.model.update(t,g,z);self.diag=self.model.diag;self.state=e.state;return e
        if self.state=='RESELECT' or gap>250000000:
            self.state='RESELECT';return Estimate('RESELECT','preview_stopped')
        for q in self.options:q['measurements'].append(q['tr'].update(t,g,z))
        self.steps+=1
        if self.steps<self.preview:return Estimate('PREVIEW','checking')
        for q in self.options:q['rank']=self._rank(q)
        pool=[q for q in self.options if q['rank'] is not None]
        if not pool and self.steps<2*self.preview:return Estimate('PREVIEW','retry')
        if not pool:
            self.state='RESELECT';return Estimate('RESELECT','unstable_selection')
        best=max(pool,key=lambda q:q['rank']);self.model=best['tr'];self.selection=dict(self.model.selection,rank17=best['rank'],proposal=best['box'])
        self.diag=self.model.diag;self.state='LOCK';return best['measurements'][-1]
