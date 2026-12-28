"""Causal post-processor for a single selected target. Input: seconds, mm, xyxy pixels.
None means no new usable depth, never re-use a missing estimate as a measurement.
Shadow mode only: no camera, tracker, UI or motor side effects.
"""
from collections import deque
from dataclasses import dataclass
from math import exp, isfinite, sqrt, log
from statistics import median

METHODS = ('D0','D1','D2','D3','D4','D5','D6','D7')

@dataclass(frozen=True)
class Reading:
    mm: float | None
    state: str
    reason: str

class Stabilizer:
    def __init__(self, method='D6'):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.last_time = None
        self.target = None
        self.clear()

    def clear(self):
        self.history = deque(maxlen=5)
        self.x = self.v = 0.
        self.a, self.b, self.c = 16., 0., 400.
        self.accept_time = self.pending = None
        self.fast_until = -1e30

    def update(self, t, z, box, locked=True, support=9, target=1):
        if not isfinite(t) or (self.last_time is not None and t <= self.last_time):
            raise ValueError('non-monotonic timestamp')
        if self.target != target or (self.last_time is not None and t-self.last_time > .35):
            self.clear()
        self.target, self.last_time = target, t
        if not locked or box is None or z is None or not isfinite(z) or z<=0:
            self.clear()
            return Reading(None, 'INVALID', 'missing_or_unlocked')
        x,y,r,b = box
        if not all(isfinite(k) for k in box) or r<=x or b<=y:
            self.clear()
            return Reading(None,'INVALID','bad_box')
        method = self.method
        if method in ('D5','D6','D7') and support < 6:
            self.clear()
            return Reading(None,'INVALID','low_support')
        scale = sqrt((r-x)*(b-y))
        if not self.history:
            self.x, self.accept_time = z,t
            self.history.append((t,z,scale))
            return Reading(z,'INIT','new_track')
        dt = t-self.accept_time
        old = [q for q in self.history if t-q[0] <= .5]
        if not old: old = [self.history[-1]]
        _,prev,_ = old[-1]
        # A box change is corroboration, not a hard requirement for slow motion.
        _,z0,s0 = old[0]
        dl = log(scale/s0)
        dz = z-z0
        evidence = abs(dl) >= .033 and dl*dz<0 and abs(dz)>4
        if method=='D7':
            return self._bounded_ema(t,z,scale,dt,prev,evidence,support)
        if abs(z-prev)>max(9.,.022*prev) and method in ('D5','D6'):
            # Only a fresh, similar second depth can confirm an abrupt change.
            confirmed = self.pending is not None and t-self.pending[0] <= .18 and abs(z-self.pending[1])<=max(6.,.02*z)
            consistent = evidence and abs(log(z/z0)+dl)<.085
            if not (confirmed or consistent):
                self.pending = (t,z)
                if dt>.35:
                    self.clear()
                    return Reading(None,'INVALID','unstable_reset')
                return Reading(None,'REVIEW','jump_unconfirmed')
        self.pending = None
        self.accept_time=t
        self.history.append((t,z,scale))
        if method in ('D0','D5'):
            self.x=z
        elif method=='D1':
            self.x=median([q[1] for q in self.history][-3:])
        elif method=='D2':
            self.x+=(1-exp(-dt/.22))*(z-self.x)
        else:
            # D3: fixed constant-velocity Kalman. D4: adapt from depth only.
            # D6: D4 + scale assistance, support check and abrupt-change review.
            if method in ('D4','D6'):
                recent=[q[1] for q in self.history]
                ramp = (len(recent)>=4 and abs(recent[-1]-recent[-4])>6 and
                        all((u-v)*(recent[-1]-recent[-4])>=0 for u,v in zip(recent[-3:],recent[-4:-1])))
                if ramp or (method=='D6' and evidence): self.fast_until=t+.26
                fast=t<=self.fast_until
                self._kalman(z,dt,130. if fast else 8., 2.5 if fast else 5.,1. if fast else exp(-dt/.09))
            else:
                self._kalman(z,dt,45.,4.,1.)
        return Reading(self.x,'OUTPUT','fast' if t<=self.fast_until else 'normal')

    def _bounded_ema(self,t,z,scale,dt,prev,evidence,support):
        # No motion label or knowledge of the nominal distance. Bound response time
        # even if the image box stays quantized. A warning is not a valid command.
        hist=[q[1] for q in self.history if t-q[0]<=.45]+[z]
        tail=hist[-5:]
        span=tail[-1]-tail[0]
        path=sum(abs(u-v) for u,v in zip(tail,tail[1:]))
        trend=len(tail)>=4 and abs(span)>=3 and abs(span)>=.72*path
        supported=evidence and abs(log(z/self.history[0][1])+log(scale/self.history[0][2])) < .085
        jump=abs(z-prev)>max(9.,.022*prev)
        # Do not infer movement from a single extreme sample at the end of a flat run.
        confirm=(self.pending is not None and t-self.pending[0]<=.18 and abs(z-self.pending[1])<=max(6.,.02*z))
        if supported or confirm or (trend and not jump):self.fast_until=t+.22
        risk=jump and not supported and not confirm
        self.pending=(t,z) if risk else None
        fast=t<=self.fast_until
        tau=.065 if fast else .32
        residual=z-self.x
        if risk:
            residual=max(-7.,min(7.,residual))
            tau=.32
        self.x+=(1-exp(-dt/tau))*residual
        self.history.append((t,z,scale));self.accept_time=t
        # Keep display and eligibility separate. No physical control in this module.
        if risk or abs(z-self.x)>max(10.,.03*z) or support<7:
            return Reading(self.x,'CAUTION','jump' if risk else 'disagreement')
        return Reading(self.x,'OUTPUT','fast' if fast else 'normal')

    def _kalman(self,z,dt,accel,noise,damp):
        # F=[[1,dt*damp],[0,damp]], Q=accel^2 * [dt^2/2,dt] outer product.
        q=(accel*dt)**2
        c=self.c*damp*damp
        b=self.b*damp
        a=self.a+2*dt*b+dt*dt*(c+q*.25)
        b=b+dt*(c+.5*q)
        c+=q
        h=a+noise**2
        self.v*=damp
        self.x+=dt*self.v
        residual=z-self.x
        self.x+=a/h*residual
        self.v+=b/h*residual
        self.a,self.b,self.c=a*noise**2/h,b*noise**2/h,c-b*b/h
