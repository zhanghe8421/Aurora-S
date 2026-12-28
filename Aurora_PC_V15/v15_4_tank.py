"""V15.4: low-speed image-space prior for hand-selected rigid targets only."""
from collections import deque
from math import hypot
from fusion import Fusion, ScalePatch, FlowAssist, np


class TankPatch(ScalePatch):
    def __init__(self, original, ts, fixed):
        super().__init__(original)
        if fixed:
            self.refs = {0: self.root}
        h,w = self.ref.shape
        self.history = deque([(ts, self.x+w/2, self.y+h/2)], maxlen=30)

    def prepare(self, ts, width):
        # History contains accepted observations only. Never integrate a blind prediction.
        last,x,y = self.history[-1]
        dt = max(0., min((ts-last)*1e-9, 1.5))
        vx = vy = 0.
        for t,u,v in self.history:
            delta = (last-t)*1e-9
            if .16 <= delta <= .55:
                vx,vy = (x-u)/delta, (y-v)/delta
                break
        speed = hypot(vx,vy)
        if speed < width*.009:
            vx = vy = 0.
        factor = min(1., width*.075/max(1., speed)) * min(dt, 1.)
        self.cx,self.cy = x+vx*factor, y+vy*factor
        # Include a stop after a slow move, but do not open the whole template search
        # window to a second, stationary copy after an occlusion.
        self.radius = max(6., min(12., .20*min(self.ref.shape))) + width*.028*dt

    def peak_filter(self, scores, u0, v0):
        yy,xx = np.ogrid[:scores.shape[0],:scores.shape[1]]
        scores[(xx+u0-self.cx)**2 + (yy+v0-self.cy)**2 > self.radius**2] = -1.


class TankFlow(FlowAssist):
    def update(self, patch, g, ts, fps, enable):
        patch.prepare(ts, g.shape[1])
        box,state,score = super().update(patch, g, ts, fps, enable)
        if box:
            x,y,r,b = box
            patch.history.append((ts,(x+r)/2,(y+b)/2))
        return box,state,score

    def predict(self,g,ts,x,y,w,h):
        # A large optical-flow displacement must not bypass the slow-motion gate.
        result = super().predict(g,ts,x,y,w,h)
        if result is not None:
            (u,v),_ = result
            if hypot(u+w/2-self.gate.cx,v+h/2-self.gate.cy) <= self.gate.radius:
                return result
        return None


class TankFusion(Fusion):
    def select(self,frame,xyxy):
        if frame.cfg.mode == 'roi':
            x,y,r,b = map(int,xyxy)
            h,w = frame.raw.shape[:2]
            if not (0 <= x < r <= w and 0 <= y < b <= h):
                self.clear()
                raise ValueError('请在画面内完整框选目标')
        super().select(frame,xyxy)
        if self.mode == 'roi':
            self.patch = TankPatch(self.patch, frame.ts, not frame.cfg.scale)
            self.flow = TankFlow(self.flow.prev,frame.ts)
            self.flow.gate = self.patch

    def step(self,pair,cfg):
        result = super().step(pair,cfg)
        if cfg.mode == 'roi':
            # In-memory only: while dragging, probe the exact displayed frame, not the latest depth.
            result.preview_depth = pair[2]
            result.preview_cal = pair[3]
            if self.patch is not None:
                result.m['track_reason'] = 'tank_'+result.state.lower()
        return result
