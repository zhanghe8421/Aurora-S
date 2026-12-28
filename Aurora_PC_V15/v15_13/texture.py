"""V15.13: selection-only layout planning, frozen for the life of a selection."""
from math import hypot
import cv2 as cv
import numpy as np
from v15_11.foreground import Foreground


def layout(image,mask):
    """Find 3–4 disjoint, depth-supported patches at one scale. No future frames."""
    h,w=image.shape;span=min(w,h)
    gx=cv.Sobel(image,cv.CV_32F,1,0);gy=cv.Sobel(image,cv.CV_32F,0,1)
    for side in dict.fromkeys(max(6,round(span*f)) for f in (.30,.25,.20)):
        if side*2>span:continue
        def axis(n):return np.unique(np.rint(np.linspace(0,n-side,min(15,n-side+1))).astype(int)).tolist()
        options=[]
        for y in axis(h):
            for x in axis(w):
                sl=np.s_[y:y+side,x:x+side];q=image[sl];support=float(mask[sl].mean())
                if support<.80 or q.std()<6:continue
                a,b=gx[sl],gy[sl];xx=float((a*a).mean());yy=float((b*b).mean());xy=float((a*b).mean())
                minor=max(0.,.5*(xx+yy-hypot(xx-yy,2*xy)))
                score=.45*min(1.,q.std()/32)+.30*min(1.,minor/1500)+.25*support
                options.append((float(score),x,y))
        # Try several seeds: a greedy central patch can split a narrow texture band.
        best=None
        for start in sorted(options,reverse=True)[:12]:
            picked=[start]
            while len(picked)<4:
                pool=[]
                for score,x,y in options:
                    if any(max(abs(x-u),abs(y-v))<side for _,u,v in picked):continue
                    sep=min(hypot(x-u,y-v) for _,u,v in picked)/span
                    pool.append((score+.20*sep,(score,x,y)))
                if not pool:break
                picked.append(max(pool)[1])
            if len(picked)<3:continue
            spread=max(hypot(x-u,y-v) for _,u,v in picked for _,x,y in picked)/span
            if spread<.45:continue
            rank=(len(picked),sum(a for a,_,_ in picked)+.3*spread)
            if best is None or rank>best[0]:best=(rank,picked)
        if best:
            return [(x,y,image[y:y+side,x:x+side]) for _,x,y in best[1]]
    return []


class Texture(Foreground):
    def __init__(self,*,extended=False,check_context=True):
        super().__init__(extended=extended,competition=True)
        self.check_context=check_context

    def select(self,ts_ns,gray,z,box):
        cores=super().select(ts_ns,gray,z,box)
        self.adaptive=set();self.outside={};self.fixed=set(self.panels)
        self.selection['fixed_scales']=len(self.fixed)
        # A fallback to the user's wide rectangle retains its peripheral check,
        # but Foreground normally skips tile competition on this path.
        self.retained=self.selection.get('guard')=='retain_periphery'
        if self.retained or self.selection['action']!='keep':
            x,y,r,b=self.roi;plane=self.selection['plane_m']
            valid=(abs(z[y:b,x:r]-plane)<=max(.035,.10*plane)).astype('uint8')
            for f,ref in self.templates.items():
                if f in self.fixed:continue  # Never override a valid fixed-panel veto.
                h,w=ref.shape;mask=cv.resize(valid,(w,h),interpolation=cv.INTER_NEAREST).astype(bool)
                foreground=int(mask.sum())
                panels=layout(ref,mask)
                if len(panels)<3:continue
                for u,v,patch in panels:
                    k=len(patch);mask[v:v+k,u:u+k]=False
                if mask.sum()<max(36,.20*foreground):continue
                self.panels[f]=panels;self.adaptive.add(f);self.outside[f]=mask
        self.selection.update(adaptive_scales=len(self.adaptive),available_scales=len(self.panels),
                              unit_tiles=len(self.panels.get(1.,[])),total_scales=len(self.templates))
        self.selection['recovery_check']=('original' if self.selection['action']=='keep' and not self.retained else
            'reselect' if 1. not in self.panels else 'limited' if len(self.panels)<len(self.templates) else 'ready')
        if self.selection['recovery_check']=='reselect':
            self.state='IDLE';raise ValueError('无法形成至少三个独立复核区，请重选带纹理区域')
        return cores

    def _compete(self,c,g,z,elapsed):
        _,x,y,_,_,depth,f=c
        self.diag['layout']='adaptive' if f in self.adaptive else 'fixed' if f in self.fixed else 'unavailable'
        result=super()._compete(c,g,z,elapsed)
        if result!='supported' or f not in self.adaptive or not self.check_context:return result
        # Spatially clustered texture may be a copied label. Require support
        # from the rest of the originally visible surface, never as a new vote.
        mask=self.outside[f];h,w=mask.shape
        obs=g[y:y+h,x:x+w][mask].astype(float);ref=self.templates[f][mask].astype(float)
        dz=z[y:y+h,x:x+w][mask];agree=float(np.mean(abs(dz-depth)<=max(.035,.10*depth)))
        delta=abs(obs-ref);p75=float(np.percentile(delta,75));bias=float(abs(np.median(obs-ref)))
        self.diag.update(context_depth=agree,context_error=p75,context_bias=bias)
        if agree<.60 or p75>25 or bias>18:return 'context_conflict'
        return result

    def _matches(self,g,z,elapsed):
        found,why=super()._matches(g,z,elapsed)
        if not self.retained or self.lost is None or not found or why=='ambiguous':
            return found,why
        verdict=self._compete(found[0],g,z,elapsed)
        self.diag['competition']=verdict
        if verdict=='supported':return found,why
        self.sub_pending=False;self.hits=0;self.proposal=None;self.prev_depth=None
        return [],'ambiguous' if verdict=='ambiguous' else 'tile_unconfirmed'
