"""Frozen foreground witness. No scene IDs, event markers, device or actuator I/O."""
from math import hypot, log
import cv2 as cv
import numpy as np
from v15_9.adaptive import quadrants
from v15_11.foreground import candidates
from v15_13.texture import Texture


def propose(gray, z, requested, opt):
    # Reuse the connected component BEFORE v11's peripheral fallback. The
    # operator still owns the full output rectangle and the recovery identity.
    profile = candidates(gray, z, requested, opt)
    if not profile['bounded'] or profile['contained'] < .95 or profile['action'] != 'normalize':
        return []
    x,y,r,b = profile['selected']
    plane = profile['plane_m']
    plans = []
    for ratio in (1., .9, .8):
        pad = round((r-x)*(1-ratio)/2)
        roi = x+pad,y+pad,r-pad,b-pad
        u,v,a,d = roi
        image = gray[v:d,u:a]; depth = z[v:d,u:a]
        if min(image.shape)<18 or image.shape[0]!=image.shape[1]:continue
        on = abs(depth-plane)<=max(.035,.1*plane)
        support = float(on.mean())
        contrast = sorted((float(q.std()) for q in quadrants(image)),reverse=True)
        if support<.85 or min(q.mean() for q in quadrants(on))<.65 or contrast[2]<6:continue
        quality = .50*support+.25*min(1.,contrast[2]/20)+.25*len(image)/(r-x)
        plans.append((quality,roi,float(np.median(depth[on]))))
    return sorted(plans,reverse=True)


class Ensemble(Texture):
    """V15.13 remains authoritative for every loss and every reacquisition."""
    def __init__(self, *, extended=False, ranked=True, fine=True):
        super().__init__(extended=extended)
        self.ranked=ranked;self.fine=fine

    def select(self,ts_ns,gray,z,box):
        self.context={};self.refs={};self.plans=[];self.streak=0
        self.last_observation=None
        cores=super().select(ts_ns,gray,z,box)
        if self.retained:self.plans=propose(gray,z,box,self.opt)
        if self.plans:
            quality,roi,self.base=self.plans[0] if self.ranked else max(self.plans,key=lambda p:p[1][2]-p[1][0])
            x,y,r,b=roi; self.side=r-x
            self.offset=(x-self.x,y-self.y)
            sizes=range(round(.7*self.side),round(1.3*self.side)+1) if self.fine else {round(f*self.side) for f in self.bank}
            for k in sorted(sizes):
                patch=cv.resize(gray[y:b,x:r],(k,k),interpolation=cv.INTER_AREA if k<self.side else cv.INTER_LINEAR)
                patch.flags.writeable=False;self.refs[k]=patch
                # A second frozen measurement, validated at the SAME pose. Its
                # quadrants overlap the first; never sum the two sets of votes.
                trim=max(1,round(k*.08))
                self.context[k]=(trim,patch[trim:-trim,trim:-trim])
            self.selection.update(witness=roi,rank=round(quality,4),choices=len(self.plans))
        return cores

    def _peaks(self,g,x,y,factor):
        # Only near the previous verified pose. Use a wider search to veto a
        # competing location, never to jump across the image to a new object.
        ox,oy=self.offset;span=min(64,max(32,round(1.5*self.side)))
        px=x+ox*factor;py=y+oy*factor
        l=max(0,round(px)-span);t=max(0,round(py)-span)
        win=g[t:round(py)+span+max(self.refs),l:round(px)+span+max(self.refs)]
        peaks=[]
        for k,patch in self.refs.items():
            scale=k/self.side
            if abs(scale-factor)>.11 or min(win.shape)<k:continue
            heat=cv.matchTemplate(win,patch,cv.TM_CCOEFF_NORMED)
            for _ in range(2):
                _,sc,_,(a,b)=cv.minMaxLoc(heat)
                if sc<.84:break
                peaks.append((sc,l+a,t+b,k));sep=max(4,round(.32*k))
                heat[max(0,b-sep):b+sep+1,max(0,a-sep):a+sep+1]=-1
        return peaks

    @staticmethod
    def _rival(peaks):
        if not peaks:return False
        sc,u,v,k=max(peaks)
        return sc>=.93 and any(sc-s<.075 and hypot(u-a+(k-h)/2,v-b+(k-h)/2)>max(4,.32*k)
                              for s,a,b,h in peaks)

    def _probe(self,g,z):
        ox,oy=self.offset;H,W=g.shape
        peaks=self._peaks(g,self.x,self.y,self.factor)
        if not peaks:return None,'weak'
        sc,u,v,k=max(peaks);scale=k/self.side
        if sc<.93:return None,'weak'
        if self._rival(peaks):return None,'rival'
        sl=np.s_[v:v+k,u:u+k];ap,dv,depth=self._plane(self.refs[k],g[sl],z[sl])
        if depth is None or min(ap,dv)<3:return None,'votes'
        if abs(log(scale*depth/self.base))>.10:return None,'projection'
        f=min(self.bank,key=lambda a:abs(a-scale));w,h,_=self.bank[f]
        x=round(u-ox*scale+(self.w*scale-w)/2);y=round(v-oy*scale+(self.h*scale-h)/2)
        if min(x,y)<0 or x+w>W or y+h>H:return None,'boundary'
        last=self.last_observation
        if last is None or abs(depth-last[2])>max(.020,.06*last[2]) or abs(depth-self.z)>max(.035,.09*self.z):return None,'range'
        if hypot(x+w/2-last[0],y+h/2-last[1])>4:return None,'motion'
        trim,inner=self.context[k];crop=np.s_[v+trim:v+k-trim,u+trim:u+k-trim]
        a,d,m=self._plane(inner,g[crop],z[crop])
        if m is None or abs(m-depth)>.015:return None,'inner'
        # The entire foreground (including the low-texture quadrant) must
        # still resemble the seed. Never bridge a copied label on a new body.
        residual=cv.absdiff(g[sl],self.refs[k])
        if np.mean(residual>32)>.15 or any(np.median(q)>20 for q in quadrants(residual)):
            return None,'surface'
        return (sc,x,y,ap,dv,depth,f),'ok'

    def _matches(self,g,z,elapsed):
        found,why=super()._matches(g,z,elapsed)
        # A competing patch must not disappear just because the state machine
        # switched from local tracking to recovery (which searches a smaller window).
        if self.refs and self.lost is not None and found:
            _,x,y,_,_,_,factor=found[0]
            if self._rival(self._peaks(g,x,y,factor)):
                self.diag.update(refusal='rival',competition='ambiguous')
                self.sub_pending=False;self.hits=0;self.proposal=None;self.prev_depth=None
                return [],'ambiguous'
        partial = len(found)==1 and found[0][5] is None and why=='appearance'
        if ((found and not partial) or why!='appearance' or not self.refs or self.lost is not None
                or self.state!='LOCK' or self.streak<3 or z is None or self.ts<self.cooldown_until):return found,why
        q,reason=self._probe(g,z)
        if q is None:
            self.diag['refusal']=reason;return found,why
        if partial:
            x,y,_,f=self._point(found[0]);a,b,_,h=self._point(q)
            if hypot(x-a,y-b)>4 or abs(f-h)>.101:return found,why
        self.diag['witness']=True
        return [q],'witness'

    def update(self,ts_ns,gray,z):
        e=super().update(ts_ns,gray,z)
        if e.state!='LOCK' or e.depth_m is None:
            self.streak=0;self.last_observation=None
        else:
            x,y,r,b=e.box;self.last_observation=((x+r)/2,(y+b)/2,e.depth_m)
            if not self.diag.get('witness'):self.streak=min(3,self.streak+1)
        return e
