"""Conservative visual assistance; all time deltas use sensor nanoseconds."""
import cv2 as cv
import numpy as np
from collections import deque
from math import dist

class FlowAssist:
    def __init__(self,gray,ts):
        self.prev,self.ts=gray,ts
        self.streak=0

    def predict(self,g,ts,x,y,w,h):
        if not 0<ts-self.ts<=220_000_000: return None
        pts=cv.goodFeaturesToTrack(self.prev[y:y+h,x:x+w],48,.025,3,blockSize=3)
        if pts is None or len(pts)<5:return None
        pts+=np.float32([x,y])
        args=dict(winSize=(15,15),maxLevel=2)
        q,s,e=cv.calcOpticalFlowPyrLK(self.prev,g,pts,None,**args)
        back,s2,_=cv.calcOpticalFlowPyrLK(g,self.prev,q,None,**args)
        mask=(s.ravel()>0)&(s2.ravel()>0)&(e.ravel()<23)&(np.linalg.norm((back-pts)[:,0],axis=1)<1.2)
        delta=(q-pts)[mask,0];n=len(pts)
        if len(delta)<5:return None
        shift=np.median(delta,axis=0)
        keep=np.linalg.norm(delta-shift,axis=1)<=1.8
        if keep.sum()<max(5,.62*n):return None
        spread=np.ptp(pts[mask,0][keep],axis=0)
        if (spread<np.array([w,h])*.20).any():return None
        return np.array([x,y])+np.median(delta[keep],axis=0),int(keep.sum())

    def update(self,patch,g,ts,fps,enable):
        x,y,miss=patch.x,patch.y,patch.miss
        h,w=patch.ref.shape
        index=getattr(patch,"index",None)
        if index is not None:patch.elapsed=(ts-self.ts)/1e9
        box,state,score=patch.update(g,fps)
        self.method='模板' if box else '等待';self.inliers=0
        pred=self.predict(g,ts,x,y,w,h) if enable and not miss else None
        if pred is not None:
            pos,self.inliers=pred
            u,v=map(int,np.rint(pos));H,W=g.shape
            if box and dist(((box[0]+box[2]-w)/2,(box[1]+box[3]-h)/2),pos)>max(4,.2*min(w,h)):
                # A distinct peak on a competing object must not update the reference.
                patch.x,patch.y,patch.miss,patch.candidate=x,y,1,None
                if index is not None:patch.index,patch.ref=index,patch.refs[index]
                self.method='光流冲突'
                return None,'SEARCH',score
            if box is None and state=='SEARCH' and self.streak<6 and 0<=u<=W-w and 0<=v<=H-h:
                local=float(cv.matchTemplate(g[v:v+h,u:u+w],patch.ref,cv.TM_CCOEFF_NORMED)[0,0])
                if local>=.72 and local>=score-.045:
                    patch.x,patch.y,patch.miss,patch.candidate=u,v,0,None
                    box,state,score=(u,v,u+w,v+h),'LOCK',local
                    self.method='光流辅助'
        if box:
            self.streak=self.streak+1 if self.method=='光流辅助' else 0
            self.prev,self.ts=g,ts
        return box,state,score

class Spatial:
    """Keep validated 3-D anchor across a short interruption. Do not propagate old ranges."""
    def __init__(self):
        self.anchor=self.pending=None
        self.recover=False
        self.blocked=False

    def check(self,ts,box,m):
        if box is None:
            self.recover=self.anchor is not None
            self.pending=None
            return m,False
        if self.blocked:return self.reject(m,'空间冲突，请重选'),True
        if not m['valid']:
            self.pending=None
            return m,False
        xyz=(m['x_m'],m['y_m'],m['z_m']);z=xyz[2]
        if self.anchor:
            old,p=self.anchor;dt=(ts-old)/1e9
            # Static / slow-target prior in the camera frame; not a world model.
            dz=abs(z-p[2]);d3=dist(xyz,p)
            limit=max(.025,.10*p[2])+.12*min(dt,.25)
            cross=d3>max(.06,.30*p[2])+.25*min(dt,.25)
            m=dict(m,delta_z_m=dz,delta_xyz_m=d3)
            if self.recover and dt<=2.3 and (dz>limit or cross):
                self.blocked=True
                return self.reject(m,'恢复位置冲突，请重选'),True
            if dt<=.8 and (dz>limit or cross):
                n=1
                if self.pending:
                    t,q,k=self.pending
                    if ts-t<=220_000_000 and dist(q,xyz)<max(.025,.10*z):n=k+1
                self.pending=(ts,xyz,n)
                if n<3:return self.reject(m,'空间跳变复核 %d/3'%n),False
                m=dict(m,reconfirmed=True)
        self.anchor=(ts,xyz);self.pending=None;self.recover=False
        return m,False

    @staticmethod
    def reject(m,reason):
        return dict(valid=False,reason=reason,candidate_z_m=m.get('z_m'),
                    **{k:m[k] for k in ('points','samples','support','delta_z_m','delta_xyz_m') if k in m})

class Approach:
    def __init__(self):self.hist=deque(maxlen=4)
    def estimate(self,ts,box,w,h):
        if not box or self.hist and ts-self.hist[-1][0]>220_000_000:self.hist.clear()
        if not box:return None
        x,y,r,b=box;edges=np.array([x,y,w-r,h-b],float)
        self.hist.append((ts,edges))
        if len(self.hist)<4:return None
        t,d=zip(*self.hist);speeds=-np.diff(d,axis=0)/(np.diff(t)[:,None]/1e9)
        v=np.median(speeds,axis=0);good=(speeds>0).all(axis=0)&(v>np.array([w,h,w,h])*.08)
        if good.any():return max(0.,float(np.min(edges[good]/v[good])))
        return None
