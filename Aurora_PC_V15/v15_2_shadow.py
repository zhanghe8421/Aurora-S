"""Causal V15.2 experiment. No ground truth, device commands or manager writes."""
from collections import deque
from math import hypot, sqrt, log
from identity_manager import feature, difference, geom

ACTIVE = ('SEARCH', 'CONFIRM')
MODES = ('instant','last','mean','blend','motion','appearance','dual')
POLICIES = ('mean3','dual3','guard')


def overlap(a,b):
    x,y,u,v=a[:4]; l,t,r,d=b[:4]
    inter=max(0,min(u,r)-max(x,l))*max(0,min(v,d)-max(y,t))
    return inter/max(1,(u-x)*(v-y)+(r-l)*(d-t)-inter)


class Shadow:
    """Fixed 25 Hz cache experiment. One instance per explicit user selection."""
    def __init__(self,t,im,row):
        self.time=self.anchor=t
        self.initial=self.frozen=feature(im,row)
        self.ref=geom(row)
        self.v=(0.,0.)
        self.hist=deque(maxlen=5)
        self.streak={}
        self.expired=False
        self.clean=0

    def measure(self,t,im,row):
        x,y,w,h=self.ref
        a,b,c,d=geom(row)
        dt=t-self.anchor
        scale=max(10,sqrt(w*h))
        dx,dy=self.v
        err=hypot(a-x-dx*min(dt,8),b-y-dy*min(dt,8))/scale
        motion=err/(1+.08*min(dt,12))+.14*abs(log(c*d/(w*h)))
        f=feature(im,row)
        look=.75*difference(f,self.frozen)+.25*difference(f,self.initial)
        return motion,look,f

    def step(self,t,im,rows,state,tid,ranks):
        if t<=self.time: raise ValueError('non-monotonic timestamp')
        if t!=self.time+1: self.streak.clear(); self.clean=0
        self.time=t
        if state=='RESELECT': self.expired=True
        if self.expired:
            self.hist.clear(); self.streak.clear()
            return dict(rank={},advice={},reason='expired',alert=False)
        present={row[4]:row for row in rows}
        self.hist.append((t,dict(ranks)))
        values={}
        for j,rr in self.hist:
            if t-j<5:
                for i,cost in rr.items():
                    if i in present: values.setdefault(i,[]).append((j,cost))
        scores={k:{} for k in MODES}; evidence={}
        for i,observations in values.items():
            last,cost=observations[-1]; age=t-last
            avg=sum(c for _,c in observations)/len(observations)
            if age==0: scores['instant'][i]=cost
            scores['last'][i]=cost; scores['mean'][i]=avg
            motion,look,_=self.measure(t,im,present[i])
            evidence[i]=(motion,look,age)
            base=.8*cost+.2*avg+.10*age
            scores['blend'][i]=base
            scores['motion'][i]=base+.36*motion
            scores['appearance'][i]=base+1.2*look
            scores['dual'][i]=base+.36*motion+1.2*look
        rank={k:sorted(v,key=lambda i:(v[i],present[i][5],i)) for k,v in scores.items()}
        top={k:(v[0] if v else None) for k,v in rank.items()}
        def crowded(i):
            return max((overlap(present[i],r) for j,r in present.items() if j!=i),default=0.)
        dt=t-self.anchor
        alert=False
        if state=='LOCK' and tid in present:
            row=present[tid];err,look,f=self.measure(t,im,row)
            risk=crowded(tid)>.20 or err>.75 or look>.36 or dt>10 or top['dual']!=tid
            alert=risk
            # A persistent isolated lock may refresh a stale anchor, never a suggestion.
            safe=crowded(tid)<.12 and look<.28 and err<.60 and top['instant']==tid
            self.clean=self.clean+1 if safe else 0
            if self.clean>=3 and f is not None:
                new=geom(row)
                self.v=tuple(.55*self.v[k]+.45*(new[k]-self.ref[k])/dt for k in (0,1))
                self.anchor=t; self.ref=new; self.frozen=f
        else: self.clean=0
        if state not in ACTIVE:
            self.streak.clear()
            return dict(rank=rank,advice={},reason='observe',alert=alert)
        winner=top['dual']; best=rank['dual']; reason='no_candidate'
        if winner is not None:
            err,look,age=evidence[winner]
            margin=scores['dual'][best[1]]-scores['dual'][winner] if len(best)>1 else float('inf')
            if age: reason='stale'
            elif top['instant']!=winner or top['mean']!=winner: reason='disagree'
            elif dt>25: reason='long_gap'
            elif err>.75 or look>.30 or scores['instant'][winner]>.82: reason='profile'
            elif crowded(winner)>.25 or margin<.18: reason='competition'
            else: reason='pass'
        picks={'mean3':top['mean'],'dual3':winner,'guard':winner if reason=='pass' else None}
        advice={}
        for policy,i in picks.items():
            prev,n=self.streak.get(policy,(None,0))
            n=0 if i is None else (n+1 if prev==i else 1)
            self.streak[policy]=(i,n)
            if n>=3: advice[policy]=i
        if reason=='pass' and 'guard' not in advice: reason='confirm'
        return dict(rank=rank,advice=advice,reason=reason,alert=False)
