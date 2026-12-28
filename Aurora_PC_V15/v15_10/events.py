"""Shadow diagnostics. Never feed timing hints into the identity algorithm."""
from collections import deque
import cv2 as cv
import numpy as np


def surface(z,roi):
    x,y,r,b=roi
    zone=z[y:b,x:r];good=zone[np.isfinite(zone)&(zone>=.25)&(zone<=3.)]
    return float(np.median(good)) if len(good)>=zone.size*.35 and len(good) else None


def preflight(selected_z,live_depths,roi):
    # Rehearsal on first ten recorded frames for this offline study. Online,
    # supply the preceding ten preview pairs before arming, never auto-reseed.
    a=surface(selected_z,roi)
    seq=[surface(z,roi) for z in live_depths]
    valid=[x for x in seq if x is not None]
    if a is None or len(valid)<8:return 'INSUFFICIENT',a,None
    b=float(np.median(valid))
    if np.percentile(valid,90)-np.percentile(valid,10)>.035:return 'UNSTABLE',a,b
    if abs(a-b)>max(.05,.15*a):return 'RESELECT',a,b
    return 'READY',a,b


class Visibility:
    """Fixed ROI, stationary-camera presence cue only. No identity claim."""
    def __init__(self,roi):
        x,y,r,b=roi;cx=(x+r)//2;cy=(y+b)//2
        half=min(14,(r-x)//2,(b-y)//2)
        self.roi=(cx-half,cy-half,cx+half,cy+half)
        self.ref=None;self.last=None;self.missing=deque(maxlen=3);self.good=deque(maxlen=4)
        self.lost=None;self.back=None

    def step(self,i,t,g,d):
        x,y,r,b=self.roi;patch=g[y:b,x:r];depth=surface(d,self.roi)
        if self.ref is None:self.ref=patch.copy()
        if self.last is not None and t-self.last>250_000_000:
            self.good.clear();self.missing.clear()
        self.last=t
        if self.lost is None:
            corr=float(cv.matchTemplate(patch,self.ref,cv.TM_CCOEFF_NORMED)[0,0])
            if depth is None and corr<.75:self.missing.append(i)
            else:self.missing.clear()
            if len(self.missing)==3:self.lost=self.missing[0]
        elif self.back is None:
            if depth is None or patch.std()<6:self.good.clear();return
            self.good.append((i,patch.copy(),depth))
            if len(self.good)==4:
                a=self.good[0][1];zz=[q[2] for q in self.good]
                if max(zz)-min(zz)<=.025 and all(cv.matchTemplate(q[1],a,cv.TM_CCOEFF_NORMED)[0,0]>=.90 for q in self.good):
                    self.back=self.good[0][0]
