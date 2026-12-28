"""Post-freeze diagnostic on incomplete takes. NEVER mix with complete trials."""
from replay import *
from v15_16.data import SESSION,read,versions,filter_depth
from v15_15.videos import load as archive
from v15_16.bridge import Bridge
from v15_14.ensemble import Ensemble
from v15_11.evaluate import Stabilizer
from itertools import groupby

if __name__=='__main__':
    cv.setNumThreads(1);summary=[]
    for file in sorted(SESSION.glob('F*/trial.json')):
        if read(file)['state']=='COMPLETE':continue
        m,live,images,t,marks=archive(file.parent);n=len(live)
        assert m['reason']=='USER_ABORT' and m['versions']==versions() and not m['simulated'] and not m['control']
        assert n==m['persisted'] and not m['confirmation_frame']
        z=np.memmap(file.parent/'depth.f32',mode='r',dtype='<f4',shape=(n,*images.shape[1:3]))
        with np.load(file.parent/'selection.npz') as a:sel=(int(a['ts_ns']),cv.cvtColor(a['bgr'],cv.COLOR_BGR2GRAY),a['z_m'],m['roi'])
        for name,model in [('V15.14',Ensemble()),('V15.16',Bridge()),('V15.17',Smart())]:
            try:model.select(*sel)
            except ValueError as exc:
                summary.append(dict(trial=m['trial_id'],method=name,reason=str(exc)));continue
            flt=Stabilizer('D7');action=[];can=bridges=0
            for im,d,q in zip(images,z,live):
                stamp=int(q['ts_ns']);e=model.update(stamp,cv.cvtColor(im,cv.COLOR_BGR2GRAY),filter_depth(d))
                val=flt.update(stamp/1e9,None if e.depth_m is None else e.depth_m*1000,e.box,e.state=='LOCK',9,m['selection'])
                if name=='V15.14':assert e.state==q[name+'_state'] and e.reason==q[name+'_reason'] and str(e.box or '')==q[name+'_box']
                if q['phase']=='ACTION':
                    action.append(e.state=='LOCK');can+=int(val.state=='OUTPUT');bridges+=int(bool(model.diag.get('bridge')))
            rec=dict(trial=m['trial_id'],method=name,reason=m['reason'],frames=n,action_n=len(action),locked=sum(action),usable=can,gaps=sum(not a for a,_ in groupby(action)),bridges=bridges)
            print(rec);summary.append(rec)
    assert len(summary)==9;write('excluded_diagnostic',summary)
