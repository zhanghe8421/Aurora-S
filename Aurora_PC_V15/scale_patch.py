"""Template pyramid for slow approach/recession. No recursive template learning."""
from math import dist
import cv2 as cv

class ScalePatch:
    def __init__(self,patch):
        self.__dict__.update(vars(patch))
        self.root=self.ref
        h,w=self.root.shape
        self.refs={}
        for k in range(-5,8):
            size=round(w*(1+.05*k)),round(h*(1+.05*k))
            if min(size)<12:continue
            self.refs[k]=cv.resize(self.root,size,interpolation=cv.INTER_LINEAR) if k else self.root
        self.index=0
        self.elapsed=None

    peak_filter = None  # Optional per-scale spatial mask; default V15 is unchanged.

    def update(self,gray,fps):
        if self.miss>=2*fps:return None,'RESELECT',0.
        h,w=self.ref.shape;cx,cy=self.x+w/2,self.y+h/2
        # Slow-object prior in image coordinates. Bound even the blind part of a search:
        # expanding by 5 pixels per missed frame previously admitted distant clones.
        elapsed=self.elapsed if self.elapsed is not None else (1+self.miss)/fps
        limit=max(8,.30*max(w,h))+gray.shape[1]*.075*min(elapsed,1.5)
        # Include a guard band for competing peaks even outside the acceptance gate.
        radius=max(56,round(limit)+8)
        scores=[]
        # Adjacent scales while locked; wider search only after loss.
        for k,ref in self.refs.items():
            if abs(k-self.index)>(1 if not self.miss else min(12,2+self.miss)):continue
            a,b=ref.shape; x=max(0,round(cx-b/2)-radius);y=max(0,round(cy-a/2)-radius)
            crop=gray[y:round(cy+a/2)+radius,x:round(cx+b/2)+radius]
            if crop.shape[0]<a or crop.shape[1]<b:continue
            m=cv.matchTemplate(crop,ref,cv.TM_CCOEFF_NORMED)
            if self.peak_filter is not None:
                self.peak_filter(m,x+b/2,y+a/2)
            _,peak,_,(u,v)=cv.minMaxLoc(m)
            scores.append((peak-.012*abs(k-self.index),peak,k,x+u,y+v,x,y,m))
        if not scores:
            self.miss+=1;self.candidate=None;return None,'SEARCH',0.
        _,peak,k,u,v,*_=max(scores,key=lambda q:q[0]);a,b=self.refs[k].shape
        pos=(u+b/2,v+a/2);rival=-1.
        # Suppress only the winning physical location across all scales.
        for _,_,j,_,_,x,y,m in scores:
            hh,ww=self.refs[j].shape;dx=round(pos[0]-x-ww/2);dy=round(pos[1]-y-hh/2)
            m[max(0,dy-hh//3):max(0,dy+hh//3+1),max(0,dx-ww//3):max(0,dx+ww//3+1)]=-1
            rival=max(rival,float(m.max()))
        if dist(pos,(cx,cy))>limit or peak<(.68 if k==self.index else .74) or peak-rival<.06:
            self.candidate=None;self.miss+=1;return None,'SEARCH',peak
        if self.miss and (self.candidate is None or dist(self.candidate[:2],pos)>12 or abs(self.candidate[2]-k)>1):
            self.candidate=(*pos,k);self.miss+=1;return None,'CONFIRM',peak
        self.x,self.y,self.index,self.ref=u,v,k,self.refs[k]
        self.miss=0;self.candidate=None
        return (u,v,u+b,v+a),'LOCK',peak
