"""One user selection, independent of ByteTrack IDs. All times are camera ns."""
from collections import deque
from math import hypot, log, sqrt, dist
import cv2 as cv
import numpy as np


def geom(r):
    x,y,u,v=r[:4]
    return (x+u)*.5,(y+v)*.5,max(1,u-x),max(1,v-y)


def feature(im,r):
    # Normalized luminance patch + robust grayscale histogram (Aurora mono).
    h,w=im.shape[:2]
    x,y,u,v=(round(a) for a in r[:4]); roi=im[max(0,y):min(h,v),max(0,x):min(w,u)]
    if roi.size==0:return None
    if roi.ndim==3:roi=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    z=cv.resize(roi,(12,8),interpolation=cv.INTER_AREA).astype(np.float32)
    hist=cv.calcHist([z],[0],None,[16],[0,256]).ravel()/z.size
    d=z-z.mean(); return np.sqrt(hist),d.ravel()/max(10,cv.norm(d))


def difference(a,b):
    if a is None or b is None:return 1.
    return max(0.,.62*(1-float(a[0]@b[0]))+.19*(1-float(a[1]@b[1])))


class Identity:
    def __init__(self,uid,ts,im,row,variant='full'):
        self.uid=uid;self.variant=variant
        self.tid=row[4];self.history=[self.tid];self.ts=ts
        self.box=row[:4];self.vx=self.vy=0.
        self.first=self.recent=feature(im,row);self.bank=deque([self.first],maxlen=5)
        self.pending=None;self.wins=self.stable=0;self.ranks=[];self.reason='selected'
        self.switched=None;self.neighbors={};self.miss=None;self.rejected=False

    def pause(self,ts,reason,keep=False):
        if self.miss is None:self.miss=ts
        self.reason=reason
        if not keep:self.pending=None;self.wins=0
        return None,('CONFIRM' if keep else 'SEARCH'),None

    def update(self,ts,im,rows):
        dt=(ts-self.ts)*1e-9
        if dt<=0:raise ValueError('non-increasing frame time')
        self.ranks=[];self.rejected=False
        if self.miss is not None and ts-self.miss>=2_000_000_000:
            self.reason='timeout';return None,'RESELECT',None
        x,y,w,h=geom(self.box); scale=max(10,sqrt(w*h))
        horizon=min(dt,.32); px=x+self.vx*horizon;py=y+self.vy*horizon
        # The search radius grows with elapsed time, not number of processed frames.
        radius=min(2.2,.54+2.65*dt); ranked=[];near={}
        for row in rows:
            i=row[4];a,b,c,d=geom(row)
            err=hypot(a-px,b-py)/scale
            if err<2.5 and i!=self.tid:near[i]=ts
            if err>radius+.28:continue
            shape=abs(log(c*d/(w*h)));aspect=abs(log(c*h/(w*d)))
            if shape>1.12 or aspect>1.85:continue
            f=feature(im,row); short=difference(f,self.recent)
            long=min(difference(f,k) for k in self.bank)
            look=.62*short+.24*long+.14*difference(f,self.first)
            old=i==self.tid
            prior=i in self.neighbors and self.neighbors[i]<=self.ts
            cost=err/(1+min(1,2*dt))+.18*shape+.07*aspect+.8*look+.06*(1-row[5])
            cost+=(-.14 if old else (.22 if prior else 0))
            ranked.append((cost,i,row,f,err,look,shape,prior))
        ranked.sort(key=lambda z:z[0]);self.ranks=[(a[1],round(a[0],4)) for a in ranked[:3]]
        if not ranked:
            self.rejected=any(r[4]==self.tid for r in rows)
            return self.pause(ts,'out_of_gate' if self.rejected else 'no_candidate')
        cost,i,row,f,err,look,shape,prior=ranked[0]
        margin=ranked[1][0]-cost if len(ranked)>1 else 9
        old=i==self.tid; recovery=self.miss is not None or not old
        if self.variant=='same' and not old:return self.pause(ts,'cross_disabled')
        if self.variant!='fast':
            # No switch to a known neighbor on motion alone. Freeze the profile on ambiguity.
            risk=(err>radius or look>.50 or cost>.84 or
                  (not old and (cost>.64 or look>.30 or shape>.72 or dt>1.1 or prior)) or
                  (margin<(.12 if recovery else .045) and (recovery or err>.19)))
            if self.variant in ('full','same') and not old:
                risk |= dt>.36 or cost>.42 or err>.46 or shape>.42 or margin<.2 or look>.22
            if risk:
                self.rejected=True;return self.pause(ts,'ambiguous' if margin<.12 else 'conflict')
        if recovery:
            if self.pending is None or self.pending[0]!=i or ts-self.pending[1]>220_000_000 or dist(geom(row)[:2],self.pending[2])>.6*scale:
                self.wins=0
            self.pending=(i,ts,geom(row)[:2]);self.wins+=1
            if self.wins<(1 if self.variant=='fast' else (2 if old else 3)):
                return self.pause(ts,'confirm',True)
        if not old and self.variant=='full':
            # Require direct texture agreement at takeover, then inhibit chained switches.
            if (self.switched is not None and ts-self.switched<500_000_000) or f is None or self.recent is None or float(f[1]@self.recent[1])<.60:
                self.rejected=True;return self.pause(ts,'texture_or_cooldown')
        if not old:
            self.history.append(i);self.switched=ts
        self.reason='cross_id' if not old else ('resume' if recovery else 'continuity')
        a,b,_,_=geom(row);self.tid=i;self.box=row[:4];self.ts=ts
        weight=.48 if not recovery else .8
        self.vx=(1-weight)*self.vx+weight*(a-x)/dt
        self.vy=(1-weight)*self.vy+weight*(b-y)/dt
        self.pending=self.miss=None;self.wins=0;self.neighbors=near
        self.stable=self.stable+1 if not recovery and margin>.16 and look<.30 and err<.34 else 0
        if self.stable>=2:self.recent=f
        if self.stable>=8 and self.stable%8==0 and row[5]>.35:self.bank.append(f)
        return self.box,'LOCK',row[5]
