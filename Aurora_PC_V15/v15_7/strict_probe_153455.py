"""One diagnostic change in memory, never a change to the production tracker."""
from audit_153455 import *
from v15_7.recovery import VisualDepthRecovery,options
from v15_6c.recovery import Recovery as C
class StrictReentry(VisualDepthRecovery):
    def _matches(self,g,z,elapsed):
        if self.lost is None:return super()._matches(g,z,elapsed)
        self._visual_only_current=False
        return C._matches(self,g,z,elapsed)

def main():
    out=[];detail=[]
    for check in rows(OUT/'checks.csv'):
        p=S/check['trial'];m=read(p/'trial.json');ts=np.fromfile(p/'ts.i64',dtype='<i8');im,d=raw(p,len(ts));model=StrictReentry(options());f=Stabilizer('D7')
        with np.load(p/'selection.npz') as a:model.select(int(ts[0])-66666667,cv.cvtColor(a['bgr'],cv.COLOR_BGR2GRAY),a['z_m'],m['roi'])
        rr=[]
        for i,t in enumerate(ts):
            e=model.update(int(t),cv.cvtColor(im[i],cv.COLOR_BGR2GRAY),filter_depth(d[i]));z=f.update(int(t)/1e9,1000*e.depth_m if e.depth_m is not None else None,e.box,e.state=='LOCK',9,m['selection'])
            if e.reason.startswith('restored'):assert e.depth_m is not None and min(e.votes,e.depth_votes)>=3 and e.confirmations>=4
            if e.depth_m is None:assert z.state!='OUTPUT'
            rr.append(dict(key=check['key'],frame=i+1,ts_ns=int(t),state=e.state,reason=e.reason,box=e.box,depth=e.depth_m,votes=e.votes,dv=e.depth_votes,hits=e.confirmations,candidate=z.state=='OUTPUT'))
        detail.extend(rr);loss=next(i for i,a in enumerate(rr) if a['state']!='LOCK');out.append(dict(key=check['key'],loss=loss+1,restore_frames=';'.join(str(a['frame']) for a in rr if a['reason'].startswith('restored')),after_lock=sum(a['state']=='LOCK' for a in rr[loss:]),after_candidate=sum(a['candidate'] for a in rr[loss:]),final=rr[-1]['state']));print(out[-1])
    write('strict_probe.csv',out);write('strict_frames.csv',detail)
if __name__=='__main__':main()
