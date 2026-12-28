"""Offline only. Causal subregion fallback for a textured, nearly planar rigid object."""
from math import hypot, log
import cv2 as cv
import numpy as np
from v15_8.spatial import Spatial
from v15_6b.recovery import robust_z

MODES=('V15.8','depth_only','local_only','V15.9')

def tracker(mode='V15.9'):
    if mode not in MODES:raise ValueError(mode)
    return Spatial() if mode=='V15.8' else Adaptive(mode)

def corr(a,b):
    return float(cv.matchTemplate(a,b,cv.TM_CCOEFF_NORMED)[0,0])

def quadrants(arr):
    h,w=arr.shape
    for y,b in ((0,h//2),(h//2,h)):
        for x,r in ((0,w//2),(w//2,w)):
            yield arr[y:b,x:r]

class Adaptive(Spatial):
    def __init__(self,mode):
        super().__init__();self.local=mode!='depth_only';self.depth_rescue=mode!='local_only'

    def select(self,ts_ns,gray,z,box):
        out=super().select(ts_ns,gray,z,box)
        x,y,r,b=box;ref=gray[y:b,x:r];depth=z[y:b,x:r]
        self.inner=None;self.inner_bank={};self.local_lock=False;self.sub_pending=False
        if not self.local:return out
        # Largest central, textured square with good support on the selected surface.
        # Keep full box coordinates for outputs. Do not re-seed from a later frame.
        for side in range(min(self.w,self.h)//2*2,15,-2):
            u=(self.w-side)//2;v=(self.h-side)//2
            sl=np.s_[v:v+side,u:u+side];patch=ref[sl];mask=abs(depth[sl]-self.anchor)<=max(.035,.1*self.anchor)
            if mask.mean()<.92 or min(q.mean() for q in quadrants(mask))<.72:continue
            if patch.std()<10 or sum(q.std()>=6 for q in quadrants(patch))<3:continue
            self.inner=(u,v,side)
            for factor,(w,h,_) in self.bank.items():
                size=round(side*factor)
                if size<12:continue
                image=cv.resize(patch,(size,size),interpolation=cv.INTER_AREA if factor<1 else cv.INTER_LINEAR)
                self.inner_bank[factor]=((w-size)//2,(h-size)//2,image)
            break
        return out

    def _plane(self,ref,g,z):
        """One vote per disjoint quadrant, only on visually matched, measured cells."""
        if z is None or z.shape!=ref.shape or g.shape!=ref.shape:return 0,0,None
        obs=[];ap=0
        for r,a,d in zip(quadrants(ref),quadrants(g),quadrants(z)):
            if r.std()<5 or corr(a,r)<.75:continue
            ap+=1;value=robust_z(d,self.opt)
            if value is not None:obs.append(value)
        if len(obs)<3:return ap,len(obs),None
        center=float(np.median(obs));good=[w for w in obs if abs(w-center)<=max(.022,.065*center)]
        return ap,len(good),float(np.median(good)) if len(good)>=3 else None

    def _repair(self,cand,g,z):
        # A local depth outlier must not veto a near-identical planar observation.
        # No depth invention, no rescue from SEARCH, no change to identity templates.
        score,x,y,_,_,_,fac=cand;w,h,_=self.bank[fac];sl=np.s_[y:y+h,x:x+w]
        if z is None or score<.90 or abs(fac-1)>.11:return None
        ref=self.templates[fac];whole=corr(g[sl],ref)
        if whole<.93:return None
        ap,dv,m=self._plane(ref,g[sl],z[sl]);self.diag.update(plane_score=whole,plane_votes=dv)
        if m is None or abs(m-self.z)>max(.025,.06*self.z) or abs(log(fac*m/self.anchor))>.13:return None
        self.diag['repair']=1
        return (score,x,y,ap,dv,m,fac)

    def _local_candidate(self,g,z,elapsed):
        if z is None or not self.inner_bank:return None,'no_patch'
        rad=min(64,round(12+18*elapsed));H,W=g.shape;peaks=[]
        # Score all scales, including unit and growing, before testing shrinkage.
        for f,(du,dv,tmp) in self.inner_bank.items():
            if self.lost is None and abs(f-self.factor)>.101:continue
            w,h,_=self.bank[f];size=len(tmp)
            l=max(0,self.x-rad);t=max(0,self.y-rad);r=min(W-w,self.x+rad);b=min(H-h,self.y+rad)
            if r<l or b<t:continue
            area=g[t+dv:b+dv+size,l+du:r+du+size]
            heat=cv.matchTemplate(area,tmp,cv.TM_CCOEFF_NORMED)
            for _ in range(2):
                _,sc,_,(i,j)=cv.minMaxLoc(heat)
                if sc<.84:break
                peaks.append((sc,l+i,t+j,f,l+i+w/2,t+j+h/2));sep=max(4,size//3)
                heat[max(j-sep,0):j+sep+1,max(i-sep,0):i+sep+1]=-1
        if not peaks:return None,'appearance'
        sc,x,y,fac,cx,cy=max(peaks);self.diag.update(inner_score=sc,inner_scale=fac)
        if sc<.92:return None,'appearance'
        if any(sc-q[0]<.075 and hypot(cx-q[4],cy-q[5])>max(4,self.inner[2]*.32) for q in peaks):return None,'ambiguous'
        du,dv,tmp=self.inner_bank[fac];u=x+du;v=y+dv;sl=np.s_[v:v+len(tmp),u:u+len(tmp)]
        ap,n,m=self._plane(tmp,g[sl],z[sl]);self.diag.update(inner_ap=ap,inner_dv=n,inner_z=m)
        if m is None:return None,'depth_unconfirmed'
        err=abs(log(fac*m/self.anchor));self.diag['inner_error']=err
        if err>.12:return None,'scale_depth_conflict'
        if self.lost is not None:
            if fac>.90 or m<=1.09*self.anchor or abs(log(m/self.z))>.40:return None,'direction'
        elif abs(m-self.z)>max(.035,.09*self.z):return None,'depth_conflict'
        return (sc,x,y,ap,n,m,fac),'inner'

    def _matches(self,g,z,elapsed):
        if self.lost is None and self.local_lock:
            c,why=self._local_candidate(g,z,elapsed);self.diag['inner_reason']=why
            if c is not None:return [c],why
            if why=='ambiguous':return [],why
        if self.sub_pending:
            # Do not let independent full-box candidates consume inner confirmations.
            prev=self.hits,self.proposal,self.prev_depth
            self.hits=0;self.proposal=None;self.prev_depth=None;self.sub_pending=False
        else:prev=None
        found,why=super()._matches(g,z,elapsed)
        if why=='ambiguous':return found,why
        if self.lost is None:
            if self.depth_rescue and found and found[0][5] is None:
                fixed=self._repair(found[0],g,z)
                if fixed is not None:found=[fixed,*found[1:]]
            return found,why
        if found or not self.local or not self.inner_bank:return found,why
        c,reason=self._local_candidate(g,z,elapsed);self.diag['inner_reason']=reason
        if c is None:return [],'ambiguous' if reason=='ambiguous' else why
        _,x,y,_,_,m,fac=c
        if prev is not None:
            hits,proposal,zz=prev
            if proposal and hypot(x-proposal[0],y-proposal[1])<=3 and abs(fac-proposal[2])<=.101 and abs(m-zz)<=.025:
                self.hits,self.proposal=hits,proposal
        self.path='shift';self.prev_depth=m;self.sub_pending=True;self.diag['route']='inner'
        if self.ts<self.cooldown_until:
            self.hits=min(self.opt.confirmations-1,self.hits+1);self.proposal=(x,y,fac)
        return [c],reason

    def update(self,ts_ns,gray,z):
        if self.state!='IDLE' and ts_ns-self.ts>250_000_000:self.sub_pending=False
        e=super().update(ts_ns,gray,z)
        if e.state=='LOCK':
            self.local_lock=self.diag.get('route')=='inner' or self.diag.get('inner_reason')=='inner'
            self.sub_pending=False
        elif e.state!='VERIFY':self.sub_pending=False;self.local_lock=False
        return e
