"""Offline V15.8. Only the image, aligned optical Z and timestamp enter update()."""
from dataclasses import replace
from math import hypot,log
import cv2 as cv
import numpy as np
from v15_6b.recovery import Recovery as Strict,robust_z
from v15_7.recovery import VisualDepthRecovery,options,tracker as old

METHODS=('B','C','V15.7','strict','no_scale','no_temporal','no_rebase','no_anchor','V15.8')

def tracker(name='V15.8'):
    if name not in METHODS:raise ValueError(name)
    if name in METHODS[:3]:return old(name)
    return Spatial(name)

class Spatial(VisualDepthRecovery):
    """Keep the inherited time budget and strict vote gate. Rebase only at commit."""
    def __init__(self,variant='V15.8'):
        super().__init__(options());self.variant=variant

    def select(self,ts_ns,gray,z,box):
        out=super().select(ts_ns,gray,z,box)
        x,y,r,b=box;patch=gray[y:b,x:r].copy()
        self.templates={f:cv.resize(patch,(w,h),interpolation=cv.INTER_AREA if f<1 else cv.INTER_LINEAR)
                        for f,(w,h,_) in self.bank.items()}
        self.shift_seen=False;self.last_measurement=self.ts;self.prev_depth=None;self.path='';self.diag={}
        return out

    def _visual(self,g,z,elapsed):
        # Collect candidates without using historical depth to choose image scale.
        old_opt=self.opt;self.opt=replace(old_opt,depth=False)
        try:return Strict._matches(self,g,z,elapsed)[0]
        finally:self.opt=old_opt

    def _whole(self,g,cand):
        _,x,y,_,_,_,factor=cand;w,h,_=self.bank[factor];cx=x+w/2;cy=y+h/2
        best=(-1.,1.)
        for scale,patch in self.templates.items():
            hh,ww=patch.shape;u=round(cx-ww/2);v=round(cy-hh/2)
            crop=g[max(v-3,0):v+hh+3,max(u-3,0):u+ww+3]
            if crop.shape[0]<hh or crop.shape[1]<ww:continue
            score=cv.minMaxLoc(cv.matchTemplate(crop,patch,cv.TM_CCOEFF_NORMED))[1]
            if score>best[0]:best=(score,scale)
        return best

    def _shift(self,g,z,elapsed):
        if z is None:return None,'depth_unconfirmed'
        visual=self._visual(g,z,elapsed)
        if not visual:return None,'appearance'
        if len(visual)>1 and visual[0][0]-visual[1][0]<.075:return None,'ambiguous'
        c=visual[0];score,x,y,ap,_,_,fac=c
        if score<.89:return None,'weak_patch'
        whole,scale=self._whole(g,c);self.diag.update(whole=whole,scale=scale)
        if whole<.89:return None,'weak_whole'
        # Require range on the same textured cores that support the translation.
        depths=[]
        for p in self.bank[fac][2]:
            k=len(p.image);u=x+p.x;v=y+p.y;sl=np.s_[v:v+k,u:u+k]
            if cv.matchTemplate(g[sl],p.image,cv.TM_CCOEFF_NORMED)[0,0]<.76:continue
            m=robust_z(z[sl],self.opt)
            if m is not None:depths.append(m+(self.anchor-p.initial_z)/fac)
        if len(depths)<3:return None,'depth_unconfirmed'
        depth=float(np.median(depths));dv=sum(abs(t-depth)<=max(.025,.07*depth) for t in depths)
        err=abs(log(scale*depth/self.anchor));self.diag.update(projected_m=depth,log_error=err,reference_m=self.z)
        if dv<3 or abs(log(depth/self.z))>.32:return None,'depth_conflict'
        if self.variant!='no_scale':
            # Demand a visible, directionally consistent scale change vs. selection.
            # After a verified displacement the box can return to selection size.
            # Re-use the frozen selection reference, not a zero-change exception.
            home=(self.variant!='no_anchor' and self.shift_seen and whole>=.95 and
                  scale==1. and abs(log(depth/self.anchor))<=.06)
            self.diag['home']=int(home)
            if not home and (err>.135 or abs(scale-1)<.045 or (scale-1)*(self.anchor-depth)<=0):
                return None,'scale_depth_conflict'
        return (score,x,y,ap,dv,depth,fac),'shift'

    def _matches(self,g,z,elapsed):
        if self.lost is None:
            # Continuation, never re-entry. Limit the lifetime of a depth-less lock.
            found,why=super()._matches(g,z,elapsed)
            if found and found[0][5] is None and self.ts-self.last_measurement>650_000_000:
                return [],'depth_unconfirmed'
            return found,why
        self._visual_only_current=False
        # Base C matching, before its cooldown accumulator. Never mix two different
        # range hypotheses to build a four-frame confirmation.
        found,why=Strict._matches(self,g,z,elapsed)
        if len(found)>1 and found[0][0]-found[1][0]<.075:return found,'ambiguous'
        route='normal'
        if not found and self.variant!='strict' and why in ('depth_conflict','scale_depth_conflict'):
            c,why2=self._shift(g,z,elapsed);self.diag['probe']=why2
            if c is not None:found=[c];route='shift'
            elif why2=='ambiguous':return [],'ambiguous'
        if not found:return [],why
        c=found[0];score,x,y,ap,dv,depth,fac=c
        if depth is None or dv<3:return [],'depth_unconfirmed'
        if self.path!=route or (route=='shift' and self.prev_depth is not None and abs(depth-self.prev_depth)>.025):
            self.hits=0;self.proposal=None
        self.path=route;self.prev_depth=depth;self.diag['route']=route
        same=self.proposal and hypot(x-self.proposal[0],y-self.proposal[1])<=3 and abs(fac-self.proposal[2])<=.101
        if route=='shift' and self.variant=='no_temporal':
            self.opt=replace(self.opt,confirmations=1)
            self.hits=0;self.proposal=None
        elif self.ts<self.cooldown_until:
            self.hits=min(3,self.hits+1 if same else 1);self.proposal=(x,y,fac)
        return found,why

    def update(self,ts_ns,gray,z):
        self.diag={}
        # B's update is the sole authority for timeout, strict gate and lock commit.
        original=self.opt
        try:e=Strict.update(self,ts_ns,gray,z)
        finally:self.opt=original
        if e.reason=='restored' and self.path=='shift':
            if self.variant!='no_rebase':self.z=e.depth_m
            self.shift_seen=True
            e=replace(e,reason='restored_shift')
        if e.state=='LOCK':
            if e.depth_m is not None:self.last_measurement=self.ts
            self._update_trusted(e);self.prev_depth=None;self.path=''
        elif e.state=='SEARCH':self.prev_depth=None;self.path=''
        if e.state=='CONFIRM' and self.path=='shift':e=replace(e,state='VERIFY')
        return e
