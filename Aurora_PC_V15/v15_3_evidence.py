"""V15.3: causal evidence from post-NMS boxes. Never writes to Identity or Shadow."""
from v15_2_shadow import ACTIVE,overlap
from identity_manager import geom
from math import hypot,sqrt

class Evidence:
    def __init__(self):
        self.reset()
        self.last=None
        self.expired=False

    def reset(self):
        self.box=None
        self.count=self.confirmed=0
        self.track=None
        self.untracked=False

    def step(self,t,im,state,tid,shadow,decision,det,emitted):
        if self.last is not None and t<=self.last:raise ValueError('frame order')
        if self.last!=t-1 or state not in ACTIVE:self.reset()
        self.last=t
        out=dict(check=None,bridge=None,support=None,alarm=False,raw_index=None,raw_track=None,
                 reason='inactive',streak=0,via_untracked=False)
        if state=='RESELECT':self.expired=True
        if self.expired or state not in (*ACTIVE,'LOCK'):return out
        # All detections compete, including pending and below-init-threshold detections.
        guard=decision['advice'].get('guard')
        probe=tid if state=='LOCK' else guard
        idx=next((k for k,i in emitted.items() if i==probe),None)
        scored=[]
        x,y,w,h=shadow.ref
        for k,r in enumerate(det):
            a,b,_,_=geom(r)
            if hypot(a-x,b-y)>4*max(10,sqrt(w*h)) and k!=idx:continue
            err,look,_=shadow.measure(t,im,r)
            scored.append((err+1.3*look+.12*(1-r[4]),k,err,look))
        scored.sort()
        if not scored:
            self.reset();out.update(reason='no_nearby',alarm=state=='LOCK');return out
        cost,k,err,look=scored[0]; box=det[k]; track=emitted.get(k)
        margin=scored[1][0]-cost if len(scored)>1 else float('inf')
        crowd=max((overlap(box,d) for j,d in enumerate(det) if k!=j),default=0.)
        conflict=idx!=k or margin<.10 or crowd>.30
        if state=='LOCK':
            out.update(reason='lock_check',alarm=conflict,raw_index=k,raw_track=track);return out
        # Veto only on untracked competition or substantial contradiction, not weak cues alone.
        if guard is not None and idx is not None:
            own=next(c for c,j,_,_ in scored if j==idx)
            if own-cost<=.12 and not any(j not in emitted and c<=own+.10 for c,j,_,_ in scored):
                out['check']=guard
        out.update(raw_index=k,raw_track=track)
        if t-shadow.anchor>25 or err>.68 or look>.28 or margin<.15 or crowd>.25 or box[4]<.16:
            self.reset();out['reason']='ambiguous';return out
        if (self.box is None or overlap(self.box,box)<.40 or
            (self.track is not None and track is not None and self.track!=track)):
            self.reset()
        self.count+=1;self.box=box
        self.untracked |= track is None
        self.confirmed=self.confirmed+1 if track is not None else 0
        if track is not None:self.track=track
        out.update(streak=self.count,via_untracked=self.untracked,reason='collect')
        # Never suggest an unassigned detection as a real ID. Require two final tracked frames.
        if self.count>=3 and self.confirmed>=2 and track is not None:
            if decision['rank'].get('instant',[])[:1]==[track] and decision['rank'].get('dual',[])[:1]==[track]:
                out['support']=track
                if self.untracked:out['bridge']=track
                out['reason']='supported'
        return out
