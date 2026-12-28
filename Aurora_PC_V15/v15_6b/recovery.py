"""Shadow-only tracker for a manually selected, textured, nearly rigid target.
Inputs are aligned gray uint8 and optical Z (metres); no depth or box is held
through a loss. All state belongs to one selection, not to a detector ID.
"""
from collections import deque
from dataclasses import dataclass
from math import hypot, ceil
import numpy as np
import cv2 as cv

@dataclass(frozen=True)
class Options:
    multiscale: bool=False
    min_appearance_votes: int=3
    min_depth_votes: int=3
    confirmations: int=4
    recovery_cooldown_s: float=.5
    disjoint: bool=True
    multi: bool=True
    depth: bool=True
    adaptive: bool=True
    compete: bool=True
    frames: int=3
    min_z: float=.25
    max_z: float=3.
    max_search: float=6.

@dataclass(frozen=True)
class Patch:
    x:int
    y:int
    image:np.ndarray
    initial_z:float

@dataclass(frozen=True)
class Estimate:
    state:str
    reason:str
    box:tuple|None=None
    depth_m:float|None=None
    votes:int=0
    depth_votes:int=0
    score:float=0.
    runner_up:float|None=None
    confirmations:int=0
    budget_s:float=0.


def robust_z(a,opts):
    if a is None:return None
    v=a[(a>=opts.min_z)&(a<=opts.max_z)]
    if not v.size or v.size<.65*a.size:return None
    m=float(np.median(v))
    if np.count_nonzero(abs(v-m)<=max(.016,.055*m))<.75*v.size:return None
    return m


def choose(gray,depth,box,opts,side=None):
    x,y,r,b=map(int,box);w=r-x;h=b-y
    if x<0 or y<0 or r>gray.shape[1] or b>gray.shape[0] or min(h,w)<18:
        raise ValueError('Select at least 18 x 18 pixels fully inside the image')
    if depth is None or gray.shape!=depth.shape:raise ValueError('Need aligned depth at selection')
    side=side or min(22,max(8,round(.34*min(w,h))))
    valid=depth[y:b,x:r];valid=valid[(valid>=opts.min_z)&(valid<=opts.max_z)]
    if len(valid)<side**2:raise ValueError('No usable initial surface')
    plane=float(np.median(valid));choices=[]
    for v in np.unique(np.linspace(0,h-side,min(11,h-side+1)).round().astype(int)):
        for u in np.unique(np.linspace(0,w-side,min(11,w-side+1)).round().astype(int)):
            i,j=x+int(u),y+int(v);sl=np.s_[j:j+side,i:i+side];g=gray[sl];z=depth[sl]
            support=np.mean(abs(z-plane)<=max(.035,.1*plane))
            if support<.78 or g.std()<6:continue
            m=robust_z(z,opts)
            if m is None:continue
            gx=cv.Sobel(g,cv.CV_32F,1,0);gy=cv.Sobel(g,cv.CV_32F,0,1)
            corners=np.linalg.eigvalsh([[np.mean(gx*gx),np.mean(gx*gy)],[np.mean(gx*gy),np.mean(gy*gy)]])[0]
            quality=float(.4*support+.3*min(1,g.std()/28)+.3*min(1,corners/1800))
            choices.append((quality,Patch(int(u),int(v),g.copy(),m)))
    result=[]
    spacing=side if opts.disjoint else side*.74
    for quality,p in sorted(choices,key=lambda t:-t[0]):
        if any(max(abs(p.x-a.x),abs(p.y-a.y))<spacing for a in result):continue
        p.image.flags.writeable=False;result.append(p)
        if len(result)==4:break
    if len(result)<3 and side>8:return choose(gray,depth,box,opts,max(8,side-2))
    if len(result)<3:raise ValueError('Insufficient spatially separated textured cores')
    return tuple(result if opts.multi else result[:1])


class Recovery:
    def __init__(self,options=Options()):
        self.opt=options;self.state='IDLE';self.cores=()

    def select(self,ts_ns,gray,z,box):
        self.state='IDLE';self.cores=choose(gray,z,box,self.opt)
        self.ts=int(ts_ns);self.shape=gray.shape
        self.x,self.y,r,b=map(int,box);self.w=r-self.x;self.h=b-self.y
        self.factor=1.;self.bank={1.:(self.w,self.h,self.cores)}
        if self.opt.multiscale:
            for k in range(-6,7):
                if not k:continue
                factor=1+k*.05;w=round(self.w*factor);h=round(self.h*factor)
                parts=[]
                for c in self.cores:
                    side=max(6,round(c.image.shape[0]*factor))
                    patch=cv.resize(c.image,(side,side),interpolation=cv.INTER_AREA if k<0 else cv.INTER_LINEAR)
                    patch.flags.writeable=False
                    parts.append(Patch(min(w-side,round(c.x*factor)),min(h-side,round(c.y*factor)),patch,c.initial_z))
                self.bank[factor]=(w,h,parts)
        self.anchor=float(np.median([c.initial_z for c in self.cores]));self.z=self.anchor
        self.history=deque([(self.ts,self.x,self.y,self.z)],maxlen=24)
        self.cooldown_until=0
        self.lost=None;self.proposal=None;self.hits=0;self.budget=2.;self.state='LOCK'
        return self.cores

    def _start_search(self,now):
        if self.lost is not None:return
        self.lost=now;self.budget=2.
        if self.opt.adaptive:
            h=self.history
            # Frozen for this loss. A steady target earns a longer bounded search.
            settled=len(h)>=6 and (h[-1][0]-h[0][0])>=300_000_000
            drift=max(hypot(x-self.x,y-self.y) for _,x,y,_ in h)
            good=sum(z is not None for _,_,_,z in h)/len(h)
            self.budget=min(self.opt.max_search,6. if settled and drift<=3 and good>=.75 else 3.5 if settled else 2.)

    def _at_scale(self,g,z,elapsed,factor):
        w,h,cores=self.bank[factor]
        # Each template votes at a common rigid translation. No background padding.
        rad=min(64,round(12+18*elapsed));H,W=g.shape
        l=max(0,self.x-rad);t=max(0,self.y-rad);r=min(W-w,self.x+rad);b=min(H-h,self.y+rad)
        if r<l or b<t:return [],"outside"
        maps=[]
        for c in cores:
            k=c.image.shape[0]
            region=g[t+c.y:b+c.y+k,l+c.x:r+c.x+k]
            maps.append(cv.matchTemplate(region,c.image,cv.TM_CCOEFF_NORMED))
        heat=np.stack(maps);need=max(self.opt.min_appearance_votes,ceil(.66*len(maps)))
        score=np.sort(heat,axis=0)[-need:].mean(axis=0)
        score[(heat>=.76).sum(axis=0)<need]=-1
        candidates=[];problem='appearance';margin=max(4,int(.32*min(self.w,self.h)))
        for _ in range(6):
            _,peak,_,(dx,dy)=cv.minMaxLoc(score)
            if peak<.82:break
            score[max(0,dy-margin):dy+margin+1,max(0,dx-margin):dx+margin+1]=-1
            x,y=l+dx,t+dy;votes=np.flatnonzero(heat[:,dy,dx]>=.76)
            consistent=[];observed=0
            for i in votes:
                c=cores[i];k=c.image.shape[0];u=x+c.x;v=y+c.y
                m=robust_z(z[v:v+k,u:u+k],self.opt) if z is not None else None
                if m is None:continue
                observed+=1
                # Allow small perspective differences but do not learn a new plane during a loss.
                projected=m+(self.anchor-c.initial_z)/factor
                if abs(projected-self.z)<=max(.035,.09*self.z)+.006*min(elapsed,3):consistent.append(projected)
            if self.opt.depth:
                if observed-len(consistent)>=need or (observed>=need and len(consistent)<self.opt.min_depth_votes):
                    problem='depth_conflict';continue
                if self.lost is not None and len(consistent)<self.opt.min_depth_votes:
                    problem='depth_unconfirmed';continue
            depth=float(np.median(consistent)) if len(consistent)>=self.opt.min_depth_votes else None
            if factor!=1. and self.opt.depth and depth is not None and abs(depth*factor-self.anchor)>.13*self.anchor:
                problem='scale_depth_conflict';continue
            candidates.append((peak-.025*abs(factor-self.factor),x,y,len(votes),len(consistent),depth,factor))
        return candidates,problem

    def _matches(self,g,z,elapsed):
        found=[];problem='appearance'
        for factor in self.bank:
            if self.lost is None and abs(factor-self.factor)>.101:continue
            matches,why=self._at_scale(g,z,elapsed,factor)
            found.extend(matches)
            if why!='appearance':problem=why
        result=[]
        for cand in sorted(found,key=lambda c:-c[0]):
            _,x,y,_,_,_,factor=cand;w,h,_=self.bank[factor]
            if any(hypot(x+w/2-q[1]-self.bank[q[-1]][0]/2,y+h/2-q[2]-self.bank[q[-1]][1]/2)<max(4,min(self.w,self.h)*.32) for q in result):continue
            result.append(cand)
        return result,problem

    def update(self,ts_ns,gray,z):
        if self.state=='IDLE':raise RuntimeError('select first')
        now=int(ts_ns)
        if now<=self.ts:raise ValueError('non-increasing time')
        if gray.shape!=self.shape or (z is not None and z.shape!=gray.shape):raise ValueError('shape changed')
        gap=(now-self.ts)*1e-9;self.ts=now
        if gap>.8:self.state='RESELECT'
        if self.state=='RESELECT':return Estimate(self.state,'gap' if gap>.8 else 'terminal',budget_s=self.budget)
        if gap>.25:
            self._start_search(now);self.proposal=None;self.hits=0
        elapsed=(now-self.lost)*1e-9 if self.lost is not None else 0.
        if self.lost is not None and elapsed>=self.budget:
            self.state='RESELECT';return Estimate(self.state,'timeout',budget_s=self.budget)
        cand,reason=self._matches(gray,z,elapsed)
        rival=cand[1][0] if len(cand)>1 else None
        if not cand or (self.opt.compete and rival is not None and cand[0][0]-rival<.075):
            self._start_search(now);self.hits=0;self.proposal=None;self.state='SEARCH'
            if self.lost is not None and reason in ('depth_conflict','depth_unconfirmed','scale_depth_conflict','ambiguous'):
                self.cooldown_until=now+int(self.opt.recovery_cooldown_s*1e9)
            return Estimate(self.state,'ambiguous' if cand else reason,score=cand[0][0] if cand else 0.,runner_up=rival,budget_s=self.budget)
        score,x,y,v,dv,depth,factor=cand[0]
        if self.lost is not None and now < self.cooldown_until:
            self.state='CONFIRM'
            return Estimate(self.state,'cooldown',votes=v,depth_votes=dv,score=score,runner_up=rival,confirmations=self.hits,budget_s=self.budget)
        w,h,_=self.bank[factor]
        # Strict recovery gate: never re-enter LOCK from a loss below 3/4 votes.
        if self.lost is not None and (v < self.opt.min_appearance_votes or dv < self.opt.min_depth_votes):
            self.cooldown_until=max(self.cooldown_until,now+int(self.opt.recovery_cooldown_s*1e9))
            self.state='SEARCH'
            return Estimate(self.state,'strict_vote_gate',votes=v,depth_votes=dv,score=score,runner_up=rival,budget_s=self.budget)
        if self.lost is not None:
            self.hits=self.hits+1 if self.proposal and hypot(x-self.proposal[0],y-self.proposal[1])<=3 and abs(factor-self.proposal[2])<=.101 else 1
            self.proposal=x,y,factor
            if self.hits<self.opt.confirmations:
                self.state='CONFIRM'
                return Estimate(self.state,'pending',votes=v,depth_votes=dv,score=score,runner_up=rival,confirmations=self.hits,budget_s=self.budget)
        restored=self.lost is not None
        if restored:self.history.clear()
        self.state='LOCK';self.factor=factor;self.x,self.y=x,y;self.history.append((now,x,y,depth))
        if depth is not None and self.opt.depth:self.z=.85*self.z+.15*depth
        res=Estimate('LOCK','restored' if restored else 'verified' if depth is not None else '2d_only',
                     (x,y,x+w,y+h),depth,v,dv,score,rival,self.hits,self.budget)
        self.lost=None;self.proposal=None;self.hits=0
        return res
