"""Bounded, continuation-only foreground check for nearly planar rigid objects."""
from math import hypot,log
import numpy as np
import cv2 as cv
from v15_14.ensemble import Ensemble
from v15_9.adaptive import quadrants


class Bridge(Ensemble):
    def __init__(self,*,extended=False,aspect=True,plane_check=True):
        super().__init__(extended=extended)
        self.aspect=aspect
        self.plane_check=plane_check

    def select(self,ts_ns,gray,z,box):
        cores=super().select(ts_ns,gray,z,box)
        self.prev=None;self.extra_since=None;self.ref=None
        x,y,r,b=self.roi;cx,cy=self.selection['centroid']
        # Only use the central connected component; a small crop may cut off
        # part of it, but never move the anchor to a different surface.
        p=self.selection['plane_m'];band=max(.035,.1*p)
        _,labels,stats,_=cv.connectedComponentsWithStats((abs(z-p)<=band).astype('uint8'))
        j=labels[(y+b)//2,(x+r)//2]
        if not j or not (0<=cx<gray.shape[1] and 0<=cy<gray.shape[0]) or labels[cy,cx]!=j:return cores
        l,t,w,h,area=map(int,stats[j]);d=min(16,round(.44*min(w,h)))
        if (d<9 or area<.55*w*h or max(w,h)>1.75*min(w,h) or self.selection['contained']<.60
                or not (x<=cx<r and y<=cy<b) or min(cx,cy,gray.shape[1]-cx,gray.shape[0]-cy)<d):return cores
        sl=np.s_[cy-d:cy+d,cx-d:cx+d];on=labels[sl]==j;ref=gray[sl]
        if on.mean()<.84 or ref.std()<8 or sum(q.std()>=5 for q in quadrants(ref))<3:return cores
        self.ref=ref.copy();self.ref.flags.writeable=False
        self.base_z=float(np.median(z[sl][on]));self.offset16=(cx-x,cy-y)
        self.selection['bridge_roi']=(cx-d,cy-d,cx+d,cy+d)
        return cores

    def _register(self,g,z):
        px,py,depth=self.last_observation;ox,oy=self.offset16
        ax=self.x+ox*self.factor;ay=self.y+oy*self.factor
        n=len(self.ref);sz=round(n*self.factor);h,w=g.shape
        cx,cy=round(ax),round(ay);half=sz//2
        if min(cx,cy,w-cx,h-cy)<half+2:return None,'outside'
        prev=self.prev[cy-half:cy+half,cx-half:cx+half]
        radius=6
        crop=g[max(0,cy-half-radius):cy+half+radius,max(0,cx-half-radius):cx+half+radius]
        _,score,_,(ix,iy)=cv.minMaxLoc(cv.matchTemplate(crop,prev,5))
        if score<.90:return None,'temporal'
        u=max(0,cx-half-radius)+ix;v=max(0,cy-half-radius)+iy
        if hypot(u+half-ax,v+half-ay)>5:return None,'jump'
        sl=np.s_[v:v+2*half,u:u+2*half]
        ap,dv,md=self._plane(prev,g[sl],z[sl])
        self.diag.update(local_score=score,local_votes=dv)
        if md is None or min(ap,dv)<3:return None,'temporal_votes'
        # Estimate one surface rather than letting a single quadrant pull the range.
        surface=z[sl];cluster=surface[np.abs(surface-md)<=max(.022,.065*md)]
        if cluster.size<.70*surface.size:return None,'mixed'
        md=float(np.median(cluster))
        if abs(md-depth)>max(.022,.06*depth) or abs(md-self.z)>max(.035,.09*self.z):return None,'depth_jump'
        # Match the original appearance, not an accumulated template. Optical
        # range predicts height; modest horizontal foreshortening is allowed.
        scale=self.base_z/md;side=round(n*scale)
        if not .68<=scale<=1.32 or abs(scale-self.factor)>.15:return None,'scale'
        a=u+half;b=v+half;left=max(0,a-56);top=max(0,b-56);win=g[top:b+56,left:a+56]
        peaks=[]
        for ht in range(side-1,side+2):
            for wd in sorted({round(ht*f) for f in ((.68,.8,.9,1.,1.1) if self.aspect else (1.,))}):
                if wd>win.shape[1] or ht>win.shape[0]:continue
                patch=cv.resize(self.ref,(wd,ht),interpolation=cv.INTER_AREA)
                heat=cv.matchTemplate(win,patch,5)
                # Discard only demonstrably distant surfaces. An unmeasured
                # rival cannot be ruled out. Check more than just the top peak.
                for _ in range(5):
                    _,peak,_,(i,j)=cv.minMaxLoc(heat)
                    if peak<.76:break
                    sep=max(5,round(.38*ht))
                    heat[max(0,j-sep):j+sep+1,max(0,i-sep):i+sep+1]=-1
                    i+=left;j+=top
                    dist=hypot(i+wd/2-a,j+ht/2-b)
                    if dist>max(5,.38*ht):
                        rival=z[j:j+ht,i:i+wd]
                        if np.mean((rival>0)&(abs(rival-md)>max(.07,.2*md)))>=.80:continue
                    peaks.append((peak,dist,i,j,wd,ht))
        if not peaks:return None,'missing'
        sc,dist,i,j,wd,ht=max(peaks)
        self.diag.update(anchor_score=sc,aspect=wd/ht)
        if sc<.85 or dist>3.5:return None,'anchor'
        if any(s>=sc-.075 and d>max(5,.38*h0) for s,d,_,_,_,h0 in peaks):return None,'competition'
        match=cv.resize(self.ref,(wd,ht),interpolation=cv.INTER_AREA)
        area=np.s_[j:j+ht,i:i+wd];err=cv.absdiff(match,g[area])
        if np.mean(err>32)>.12 or max(np.median(q) for q in quadrants(err))>22:return None,'residual'
        if np.mean(abs(z[area]-md)<=max(.022,.065*md))<.75:return None,'surface'
        f=min(self.bank,key=lambda k:abs(k-scale));ww,hh,_=self.bank[f]
        x=round(a-ox*f);y=round(b-oy*f)
        if x<0 or y<0 or x+ww>w or y+hh>h or hypot(x+ww/2-px,y+hh/2-py)>6:return None,'motion'
        return (sc,x,y,ap,dv,md,f),'accepted'

    def _twin(self,g,z,cand):
        # Local same-frame duplicate veto, also on a pending re-entry. Do not
        # let a smaller recovery radius hide a second similar surface.
        _,x,y,_,_,depth,f=cand
        if depth is None or z is None or self.ref is None:return False
        ox,oy=self.offset16;cx=round(x+ox*f);cy=round(y+oy*f)
        d=max(8,min(14,round(.42*len(self.ref)*f)));h,w=g.shape
        if min(cx,cy,w-cx,h-cy)<d:return False
        patch=g[cy-d:cy+d,cx-d:cx+d]
        if patch.std()<8:return False
        l=max(cx-56,0);t=max(cy-56,0)
        scores=cv.matchTemplate(g[t:cy+56,l:cx+56],patch,cv.TM_CCOEFF_NORMED)
        u=cx-d-l;v=cy-d-t
        scores[max(0,v-d):v+d+1,max(0,u-d):u+d+1]=-1
        for _ in range(4):
            _,peak,_,(i,j)=cv.minMaxLoc(scores)
            if peak<.94:break
            q=z[t+j:t+j+2*d,l+i:l+i+2*d]
            if np.mean((q>0)&(abs(q-depth)>max(.07,.2*depth)))<.80:return True
            scores[max(0,j-d):j+d+1,max(0,i-d):i+d+1]=-1
        return False

    def _ambiguous(self):
        self.diag.update(competition='ambiguous',bridge_check='twin')
        self.sub_pending=False;self.hits=0;self.proposal=None;self.prev_depth=None
        return [],'ambiguous'

    def _matches(self,g,z,elapsed):
        found,why=super()._matches(g,z,elapsed)
        if found and self._twin(g,z,found[0]):return self._ambiguous()
        if (found or self.ref is None or self.prev is None or z is None or self.lost is not None
                or self.state!='LOCK' or self.streak<3 or self.last_observation is None
                or self.ts<self.cooldown_until or self.diag.get('refusal')=='rival'
                or why not in ('appearance','depth_conflict')):return found,why
        if self.extra_since is not None and self.ts-self.extra_since>1_500_000_000:return found,why
        if why=='depth_conflict' and not self.plane_check:return found,why
        cand,reason=self._register(g,z);self.diag['bridge_check']=reason
        if cand is None:return found,why
        if why=='depth_conflict':
            vis=self._visual(g,z,elapsed)
            # Do not override sustained, global depth conflicts. Only reconcile a
            # partially supported visual proposal with independently measured Z.
            if cand[0]<.93 or len(vis)!=1 or vis[0][4]<2 or vis[0][0]<.86:return found,why
            x,y,_,f=self._point(vis[0]);u,v,_,k=self._point(cand)
            if hypot(x-u,y-v)>3 or abs(f-k)>.101:return found,why
        if self._twin(g,z,cand):return self._ambiguous()
        self.diag['bridge']=why
        return [cand],'bridge'

    def update(self,ts_ns,gray,z):
        e=super().update(ts_ns,gray,z)
        if self.diag.get('bridge'):
            if self.extra_since is None:self.extra_since=self.ts
        else:self.extra_since=None
        self.prev=gray.copy() if self.ref is not None and e.state=='LOCK' and e.depth_m is not None else None
        return e
