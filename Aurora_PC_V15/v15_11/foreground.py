"""V15.11 shadow tracker. Only the selection pair and causal gray/Z frames are inputs."""
from math import hypot
import numpy as np
import cv2 as cv
from v15_10.continuity import Continuity
from v15_6b.recovery import choose


def candidates(gray,z,box,opt):
    """Anchor to a unique, locally bounded surface. Do not jump to a distant blob."""
    x,y,r,b=map(int,box);w,h=r-x,b-y;H,W=gray.shape
    if not (0<=x<r<=W and 0<=y<b<=H and min(w,h)>=18 and z is not None and z.shape==gray.shape):
        raise ValueError('Invalid selection or depth')
    cx,cy=(x+r)//2,(y+b)//2;k=min(6,min(w,h)//4)
    center=z[cy-k:cy+k,cx-k:cx+k];good=center[(center>=opt.min_z)&(center<=opt.max_z)]
    if good.size<.6*center.size:raise ValueError('No reliable depth at selection center')
    plane=float(np.median(good));band=max(.035,.10*plane)
    if np.mean(abs(good-plane)<=band)<.8:raise ValueError('Mixed depths at selection center')
    mask=((abs(z-plane)<=band)&(z>=opt.min_z)&(z<=opt.max_z)).astype(np.uint8)
    _,labels,stats,centers=cv.connectedComponentsWithStats(mask,connectivity=8)
    counts=np.bincount(labels[cy-k:cy+k,cx-k:cx+k].ravel());counts[0]=0
    j=int(counts.argmax())
    if not j or counts[j]<.55*center.size:raise ValueError('No central connected surface')
    region=labels[y:b,x:r];inside=int((region==j).sum());area=int(stats[j,4]);coverage=inside/(w*h);contained=inside/area
    pieces=np.bincount(region.ravel());pieces[0]=pieces[j]=0
    if pieces.max()>.55*inside:raise ValueError('Competing surfaces in selection')
    l,t,sw,sh,_=map(int,stats[j]);u,v=map(int,np.rint(centers[j]+.5))
    bounded=(min(sw,sh)>=18 and max(sw,sh)<=1.8*max(w,h) and max(sw,sh)<=1.65*min(sw,sh)
             and area>=.55*sw*sh and coverage>=.28 and hypot(u-cx,v-cy)<=min(8.,min(w,h)/3)
             and l>0 and t>0 and l+sw<W and t+sh<H)
    info=dict(plane_m=plane,coverage=coverage,contained=contained,centroid=(u,v),bounded=bounded)
    # Wide selection: normalize the same component to a square independent of
    # mouse corners. A tight valid sub-selection keeps the user's intent.
    wide=bounded and min(w,h)>=min(sw,sh) and contained>=.95 and coverage<.85
    # A clipped foreground is often intentional. Do not replace it with the
    # entire component. Repair a small, off-centre crop only inside a tight
    # displacement bound and only if coverage improves substantially.
    off_center=bounded and min(w,h)<min(sw,sh) and coverage<.80 and hypot(u-cx,v-cy)>.25*max(w,h)
    options=[]
    if bounded:
        half=round(min(sw,sh)/2)
        for ratio in (1.,.9,.8):
            q=round(ratio*half);a=(u-q,v-q,u+q,v+q)
            if 2*q<18 or a in options or min(a[:2])<0 or a[2]>W or a[3]>H:continue
            if not wide and (2*q>max(w,h)+6 or max(abs(a[i]-box[i]) for i in range(4))>8):continue
            fill=float(np.mean(labels[v-q:v+q,u-q:u+q]==j))
            if fill>=.78 and (not off_center or fill>=coverage+.10):options.append(a)
    requested=tuple(map(int,box))
    order=options+[requested] if wide or off_center else [requested]+options
    for roi in dict.fromkeys(order):
        try:parts=choose(gray,z,roi,opt)
        except ValueError:continue
        if abs(float(np.median([c.initial_z for c in parts]))-plane)>band:continue
        a,d,e,f=roi;fill=float(np.mean(labels[d:f,a:e]==j))
        texture=float(np.mean([min(1.,c.image.std()/24) for c in parts]))
        info.update(selected=roi,action='keep' if roi==requested else 'normalize' if wide else 'repair',
                    fill=fill,cores=len(parts),quality=round(100*(.5*fill+.25*len(parts)/4+.25*texture),1))
        return info
    raise ValueError('No usable textured selection on the center surface')


class Foreground(Continuity):
    def __init__(self,*,extended=False,competition=True):
        super().__init__(extended=extended);self.competition=competition

    def select(self,ts_ns,gray,z,box):
        self.state='IDLE';self.requested=tuple(box)
        self.selection=candidates(gray,z,box,self.opt)
        self.roi=self.selection['selected']
        result=super().select(ts_ns,gray,z,self.roi)
        # Do not strip an existing peripheral check from a valid small ROI.
        # Validate the alternative on a separate instance so a failed select cannot leave
        # this tracker initialized with a different set of cores.
        if self.selection['action']!='keep' and 1. not in self.masks:
            prior=Continuity()
            try:prior.select(ts_ns,gray,z,self.requested)
            except ValueError:pass
            else:
                if 1. in prior.masks and abs(prior.anchor-self.selection['plane_m'])<=max(.035,.1*prior.anchor):
                    self.roi=self.requested
                    result=super().select(ts_ns,gray,z,self.roi)
                    fill=self.selection['coverage']
                    texture=float(np.mean([min(1.,c.image.std()/24) for c in result]))
                    self.selection.update(action='keep',selected=self.roi,fill=fill,cores=len(result),
                                          quality=round(100*(.5*fill+.25*len(result)/4+.25*texture),1),
                                          guard='retain_periphery')
        # The four tiles never share pixels. Evaluate their votes at the SAME
        # translation and scale; four peaks on different objects are not votes.
        self.panels={}
        if self.selection['action']!='keep' and self.competition:
            for factor,tmp in self.templates.items():
                h,w=tmp.shape;side=int(.39*min(w,h));x=w//2;y=h//2
                if side<5:continue
                tiles=[]
                for v in (y-side,y):
                    for u in (x-side,x):
                        patch=tmp[v:v+side,u:u+side]
                        if patch.std()>=6:tiles.append((u,v,patch))
                if len(tiles)>=3:self.panels[factor]=tiles
        return result

    def _compete(self,c,g,z,elapsed):
        _,x,y,_,_,depth,f=c;tiles=self.panels.get(f)
        if not tiles or z is None or depth is None:return 'insufficient'
        rad=min(64,round(12+18*elapsed));w,h,_=self.bank[f]
        l=max(0,x-rad);t=max(0,y-rad);r=min(g.shape[1]-w,x+rad);b=min(g.shape[0]-h,y+rad)
        heat=[];dv=0
        for u,v,patch in tiles:
            k=len(patch);window=g[t+v:b+v+k,l+u:r+u+k]
            score=cv.matchTemplate(window,patch,cv.TM_CCOEFF_NORMED);heat.append(score)
            if score[y-t,x-l]>=.70:
                d=z[y+v:y+v+k,x+u:x+u+k]
                dv+=int(np.mean(abs(d-depth)<=max(.035,.10*depth))>=.60)
        heat=np.stack(heat);votes=(heat>=.70).sum(axis=0)
        joint=np.sort(heat,axis=0)[-3:].mean(axis=0);joint[votes<3]=-1
        own=float(joint[y-t,x-l]);sep=max(4,round(.32*min(w,h)))
        joint[max(0,y-t-sep):y-t+sep+1,max(0,x-l-sep):x-l+sep+1]=-1
        rival=float(joint.max());self.diag.update(tile_votes=int(votes[y-t,x-l]),tile_depth=dv,tile_score=own,rival=rival)
        if dv<3:return 'insufficient'
        if rival>=own-.075:return 'ambiguous'
        return 'supported'

    def _matches(self,g,z,elapsed):
        found,why=super()._matches(g,z,elapsed)
        if not found or not self.competition or self.selection['action']=='keep' or why=='ambiguous':return found,why
        # The extra test is a veto at re-entry, never a shortcut through the
        # inherited 3+3 vote gate, cooldown and four consistent frames.
        if self.lost is None and found[0][5] is None:
            # An apparent depth discontinuity is not a depth outage. Do not
            # coast through strong, measured evidence for a different surface.
            _,x,y,_,_,_,f=found[0];w,h,_=self.bank[f]
            if z is not None:
                inner=z[y+h//4:y+h-h//4,x+w//4:x+w-w//4]
                good=inner[(inner>=self.opt.min_z)&(inner<=self.opt.max_z)]
                if good.size>=.75*inner.size and np.mean(abs(good-self.z)>max(.05,.15*self.z))>=.85:
                    self.diag['competition']='depth_conflict'
                    return [],'depth_conflict'
        if self.lost is not None:
            verdict=self._compete(found[0],g,z,elapsed);self.diag['competition']=verdict
            if verdict!='supported':
                self.sub_pending=False;self.hits=0;self.proposal=None;self.prev_depth=None
                return [],'ambiguous' if verdict=='ambiguous' else 'tile_unconfirmed'
        return found,why
