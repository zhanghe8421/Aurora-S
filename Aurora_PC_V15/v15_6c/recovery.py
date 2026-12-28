"""V15.6-C: measure continuous evidence during, never bypass, the B cooldown."""
from math import hypot
from v15_6b.recovery import Recovery as Strict, Options, Estimate


def tracker(version):
    cls={'B':Strict,'C':Recovery}[version]
    return cls(Options(multiscale=True,min_appearance_votes=3,min_depth_votes=3,
                       confirmations=4,recovery_cooldown_s=.5))

class Recovery(Strict):
    """The base implementation remains the authority for ranking, depth, and timeout.
    During its blackout only, save consecutive verified hypotheses for the next
    allowed update. No position/depth history or reported lock is updated early.
    """
    def _matches(self,g,z,elapsed):
        candidates,reason=super()._matches(g,z,elapsed)
        if len(candidates)>1 and self.opt.compete and candidates[0][0]-candidates[1][0]<.075:
            return candidates,'ambiguous'
        if self.lost is not None and self.ts<self.cooldown_until and candidates:
            score,x,y,ap,dv,depth,factor=candidates[0]
            if ap>=self.opt.min_appearance_votes and dv>=self.opt.min_depth_votes and depth is not None:
                same=self.proposal is not None and hypot(x-self.proposal[0],y-self.proposal[1])<=3 and abs(factor-self.proposal[2])<=.101
                self.hits=min(self.opt.confirmations-1,self.hits+1 if same else 1)
                self.proposal=(x,y,factor)
            else:
                self.hits=0;self.proposal=None
        return candidates,reason
