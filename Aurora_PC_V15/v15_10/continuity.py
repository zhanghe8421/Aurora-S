"""Causal, observer-only V15.10; no scenario, cue, or retrospective labels."""
from collections import deque
from math import hypot
import numpy as np
from v15_9.adaptive import Adaptive


class Continuity(Adaptive):
    def __init__(self, *, cooperate=True, isolate=True, extended=False, context=True):
        super().__init__('V15.9')
        self.cooperate=cooperate
        self.isolate=isolate
        self.extended=extended
        self.context=context

    def select(self, ts_ns, gray, z, box):
        result=super().select(ts_ns,gray,z,box)
        self.support=deque(maxlen=3)
        self.ring=None
        self.masks={}
        for f,(u,v,patch) in self.inner_bank.items():
            w,h,_=self.bank[f];mask=np.ones((h,w),bool)
            mask[v:v+len(patch),u:u+len(patch)]=False
            if mask.sum()>=64:self.masks[f]=mask
        self.last_route=None
        return result

    def _start_search(self, now):
        fresh=self.lost is None
        super()._start_search(now)
        if fresh and self.extended:self.budget=15.

    def _point(self,c):
        _,x,y,_,_,z,f=c
        w,h,_=self.bank[f]
        return (x+w/2,y+h/2,z,f)

    @staticmethod
    def _agrees(a,b):
        x,y,z,f=a;u,v,d,k=b
        return (z is not None and d is not None and hypot(x-u,y-v)<=3
                and abs(z-d)<=.025 and abs(f-k)<=.051)

    def _local_candidate(self,g,z,elapsed):
        local,reason=super()._local_candidate(g,z,elapsed)
        if local is None or not self.context:return local,reason
        _,x,y,_,_,_,f=local
        mask=self.masks.get(f)
        if mask is None:return local,reason
        h,w=mask.shape
        ring=g[y:y+h,x:x+w][mask].astype(np.float32)
        # Never learn a substitute template. The peripheral pixels can only veto.
        if self.templates[f][mask].std()>=10 and ring.std()<5:
            return None,'context_missing'
        if self.ring is not None:
            ref,pt=self.ring
            # Compare aligned peripheries only near the same pose, not across a
            # real change in projected scale. Keep this veto frozen through loss.
            if pt[3]==f and self._agrees(pt,self._point(local)) and ref.std()>=8:
                a=ref-ref.mean();b=ring-ring.mean()
                score=float((a@b)/max(1.,np.linalg.norm(a)*np.linalg.norm(b)))
                self.diag['ring_corr']=score
                if score<.65:return None,'context_changed'
        return local,reason

    def _matches(self,g,z,elapsed):
        recovering=self.lost is not None
        was_local=self.local_lock
        candidates,why=super()._matches(g,z,elapsed)
        if recovering:
            # Old Spatial resets on a switch TO a full-box hypothesis, but a
            # subsequent inner proposal can inherit full-box hits in Adaptive.
            route=self.diag.get('route')
            if self.isolate and candidates and route and route!=self.last_route:
                self.diag['reset_from']=self.last_route
                self.hits=0;self.proposal=None
                if self.ts<self.cooldown_until:
                    _,x,y,_,_,_,f=candidates[0]
                    self.hits=1;self.proposal=(x,y,f)
            return candidates,why
        # Only corroborate while already following a verified scale change.
        # Never override an ambiguity, depth conflict, gap or pending search.
        if (not self.cooperate or not self.shift_seen or not self.inner_bank or was_local
                or self.state!='LOCK' or self.ts<self.cooldown_until or z is None
                or why=='ambiguous' or len(candidates)>1):
            self.support.clear();return candidates,why
        if not candidates and why!='appearance':
            self.support.clear();return candidates,why
        local,reason=self._local_candidate(g,z,elapsed)
        self.diag['peer']=reason
        if local is None or min(local[3:5])<3:
            self.support.clear();return candidates,why
        pt=self._point(local)
        if candidates:
            if self._agrees(pt,self._point(candidates[0])):
                self.support.append(pt)
                # Update the veto reference only on joint agreement, never on
                # a handover, local-only observation or an unconfirmed recovery.
                mask=self.masks.get(pt[3])
                if self.context and mask is not None:
                    h,w=mask.shape;x,y=local[1:3]
                    self.ring=(g[y:y+h,x:x+w][mask].astype(np.float32),pt)
            else:self.support.clear()
            return candidates,why
        # A fresh, unambiguous observation is mandatory, not a cached box.
        trusted=len(self.support)==3 and all(self._agrees(pt,q) for q in self.support)
        self.support.clear()
        if not trusted:return candidates,why
        self.diag.update(inner_reason='inner',handover=1)
        return [local],'inner'

    def update(self,ts_ns,gray,z):
        if ts_ns-self.ts>250_000_000:
            self.support.clear();self.last_route=None
        e=super().update(ts_ns,gray,z)
        if e.state!='LOCK':self.support.clear()
        self.last_route=self.diag.get('route') if e.state in ('CONFIRM','VERIFY') else None
        self.diag['support']=len(self.support)
        return e
