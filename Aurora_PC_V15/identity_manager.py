"""V1.5 identity manager: conservative recovery plus short optical-flow tolerance.

The optical-flow branch is only a short prediction aid. It never changes the
ByteTrack identity, never updates the appearance bank, and is rejected when a
competing detection overlaps the predicted position.
"""
from collections import deque
from math import hypot, log, sqrt, dist
import cv2 as cv
import numpy as np


def geom(r):
    x,y,u,v=r[:4]
    return (x+u)*.5,(y+v)*.5,max(1,u-x),max(1,v-y)


def feature(im,r):
    h,w=im.shape[:2]
    x,y,u,v=(round(a) for a in r[:4])
    roi=im[max(0,y):min(h,v),max(0,x):min(w,u)]
    if roi.size==0:return None
    if roi.ndim==3:roi=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    z=cv.resize(roi,(12,8),interpolation=cv.INTER_AREA).astype(np.float32)
    hist=cv.calcHist([z],[0],None,[16],[0,256]).ravel()/z.size
    d=z-z.mean()
    return np.sqrt(hist),d.ravel()/max(10,cv.norm(d))


def difference(a,b):
    if a is None or b is None:return 1.
    return max(0.,.62*(1-float(a[0]@b[0]))+.19*(1-float(a[1]@b[1])))


class Identity:
    def __init__(self,uid,ts,im,row,variant='full'):
        self.uid=uid;self.variant=variant
        self.tid=row[4];self.history=[self.tid];self.ts=ts
        self.box=tuple(row[:4]);self.vx=self.vy=0.
        self.first=self.recent=feature(im,row);self.bank=deque([self.first],maxlen=5)
        self.pending=None;self.wins=self.stable=0;self.ranks=[];self.reason='selected'
        self.switched=None;self.neighbors={};self.miss=None;self.rejected=False
        self.prev_im=im.copy() if im is not None else None
        self.predict_streak=0;self.predicted=False

    def pause(self,ts,reason,keep=False):
        if self.miss is None:self.miss=ts
        self.reason=reason;self.predicted=False
        if not keep:self.pending=None;self.wins=0
        return None,('CONFIRM' if keep else 'SEARCH'),None

    def _flow_predict(self,im,ts):
        """Return a conservative short-horizon box or None.

        This is deliberately not a replacement detector: at most three frames
        are predicted, and any competing detection in the predicted gate vetoes
        the result.
        """
        if self.prev_im is None or im is None:return None
        if self.prev_im.ndim == 3:self.prev_im = cv.cvtColor(self.prev_im, cv.COLOR_BGR2GRAY)
        if im.ndim == 3:im = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        dt=(ts-self.ts)*1e-9
        if not 0<dt<=.20:return None
        x,y,u,v=map(int, self.box); w=max(4,u-x); h=max(4,v-y)
        H,W=im.shape[:2]; x=max(0,min(W-w-1,x)); y=max(0,min(H-h-1,y))
        roi=self.prev_im[y:y+h,x:x+w]
        if roi.size==0:return None
        pts=cv.goodFeaturesToTrack(roi,32,.03,3,blockSize=3)
        if pts is None or len(pts)<6:return None
        pts=pts.astype(np.float32)+np.float32([x,y])
        q,st,err=cv.calcOpticalFlowPyrLK(self.prev_im,im,pts,None,winSize=(15,15),maxLevel=2)
        if q is None:return None
        back,st2,err2=cv.calcOpticalFlowPyrLK(im,self.prev_im,q,None,winSize=(15,15),maxLevel=2)
        if back is None:return None
        fb=np.linalg.norm((back-pts)[:,0],axis=1)
        delta=(q-pts)[:,0]
        good=(st.ravel()>0)&(st2.ravel()>0)&(err.ravel()<24)&(err2.ravel()<24)&(fb<1.8)
        if int(good.sum())<6:return None
        d=np.median(delta[good],axis=0)
        inlier=np.linalg.norm(delta[good]-d,axis=1)<=2.2
        if int(inlier.sum())<max(5,int(.65*good.sum())):return None
        if float(np.linalg.norm(d))>max(10.,.45*min(w,h)):return None
        nx=int(round(x+d[0])); ny=int(round(y+d[1]))
        if nx<0 or ny<0 or nx+w>W or ny+h>H:return None
        return (nx,ny,nx+w,ny+h)

    def _overlap_competitor(self,box,rows):
        if box is None:return True
        x1,y1,x2,y2=box
        aa=max(1,(x2-x1)*(y2-y1))
        for r in rows:
            if r[4]==self.tid:continue
            xx1=max(x1,r[0]); yy1=max(y1,r[1]); xx2=min(x2,r[2]); yy2=min(y2,r[3])
            inter=max(0,xx2-xx1)*max(0,yy2-yy1)
            bb=max(1,(r[2]-r[0])*(r[3]-r[1]))
            if inter/max(1,aa+bb-inter)>.20:return True
        return False

    def _predict_if_safe(self,ts,im,rows):
        if self.predict_streak>=3:return None
        box=self._flow_predict(im,ts)
        if box is None or self._overlap_competitor(box,rows):return None
        self.predict_streak+=1;self.predicted=True;self.reason='visual_predict'
        self.miss=self.miss or ts;self.box=box;self.ts=ts;self.prev_im=im.copy()
        return box

    def update(self,ts,im,rows):
        dt=(ts-self.ts)*1e-9
        if dt<=0:raise ValueError('non-increasing frame time')
        self.ranks=[];self.rejected=False;self.predicted=False
        if self.miss is not None and ts-self.miss>=2_000_000_000:
            self.reason='timeout';return None,'RESELECT',None
        x,y,w,h=geom(self.box); scale=max(10,sqrt(w*h))
        horizon=min(dt,.32); px=x+self.vx*horizon;py=y+self.vy*horizon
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
            old=i==self.tid; prior=i in self.neighbors and self.neighbors[i]<=self.ts
            cost=err/(1+min(1,2*dt))+.18*shape+.07*aspect+.8*look+.06*(1-row[5])
            cost+=(-.14 if old else (.22 if prior else 0))
            ranked.append((cost,i,row,f,err,look,shape,prior))
        ranked.sort(key=lambda z:z[0]);self.ranks=[(a[1],round(a[0],4)) for a in ranked[:3]]
        if not ranked:
            predicted=self._predict_if_safe(ts,im,rows) if self.miss is not None else None
            if predicted is not None:return predicted,'PREDICT',0.
            self.predict_streak=0;self.prev_im=im.copy()
            self.rejected=any(r[4]==self.tid for r in rows)
            return self.pause(ts,'out_of_gate' if self.rejected else 'no_candidate')
        cost,i,row,f,err,look,shape,prior=ranked[0]
        margin=ranked[1][0]-cost if len(ranked)>1 else 9
        old=i==self.tid; recovery=self.miss is not None or not old
        if self.variant=='same' and not old:return self.pause(ts,'cross_disabled')
        if self.variant!='fast':
            risk=(err>radius or look>.50 or cost>.84 or
                  (not old and (cost>.64 or look>.30 or shape>.72 or dt>1.1 or prior)) or
                  (margin<(.12 if recovery else .045) and (recovery or err>.19)))
            if self.variant in ('full','same') and not old:
                risk |= dt>.36 or cost>.42 or err>.46 or shape>.42 or margin<.2 or look>.22
            if risk:
                self.rejected=True;self.prev_im=im.copy()
                predicted=self._predict_if_safe(ts,im,rows) if old and self.miss is not None else None
                if predicted is not None:return predicted,'PREDICT',0.
                return self.pause(ts,'ambiguous' if margin<.12 else 'conflict')
        if recovery:
            if self.pending is None or self.pending[0]!=i or ts-self.pending[1]>220_000_000 or dist(geom(row)[:2],self.pending[2])>.6*scale:
                self.wins=0
            self.pending=(i,ts,geom(row)[:2]);self.wins+=1
            if self.wins<(1 if self.variant=='fast' else (2 if old else 3)):
                self.prev_im=im.copy();return self.pause(ts,'confirm',True)
        if not old and self.variant=='full':
            if (self.switched is not None and ts-self.switched<500_000_000) or f is None or self.recent is None or float(f[1]@self.recent[1])<.60:
                self.rejected=True;self.prev_im=im.copy();return self.pause(ts,'texture_or_cooldown')
        if not old:
            self.history.append(i);self.switched=ts
        self.reason='cross_id' if not old else ('resume' if recovery else 'continuity')
        a,b,_,_=geom(row);self.tid=i
        raw_box=tuple(row[:4])
        # Stabilize only small box jitter; do not smear genuine fast motion.
        if old and self.box is not None:
            ox,oy,ou,ov=self.box; oc=((ox+ou)/2,(oy+ov)/2); nc=((raw_box[0]+raw_box[2])/2,(raw_box[1]+raw_box[3])/2)
            if hypot(nc[0]-oc[0],nc[1]-oc[1])<.18*scale:
                aa=.72; self.box=tuple(aa*raw_box[j]+(1-aa)*self.box[j] for j in range(4))
            else:self.box=raw_box
        else:self.box=raw_box
        self.ts=ts;self.prev_im=im.copy();self.predict_streak=0
        weight=.48 if not recovery else .8
        self.vx=(1-weight)*self.vx+weight*(a-x)/dt
        self.vy=(1-weight)*self.vy+weight*(b-y)/dt
        self.pending=self.miss=None;self.wins=0;self.neighbors=near
        self.stable=self.stable+1 if not recovery and margin>.16 and look<.30 and err<.34 else 0
        if self.stable>=2:self.recent=f
        if self.stable>=8 and self.stable%8==0 and row[5]>.35:self.bank.append(f)
        return self.box,'LOCK',row[5]
