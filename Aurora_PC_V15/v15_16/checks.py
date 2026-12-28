"""Test off-path inputs at actual failure onsets, including a duplicated neighbour."""
from data import *
import copy
from v15_16.bridge import Bridge
from v15_14.ensemble import Ensemble
from v15_11.evaluate import Stabilizer

def test():
    src=cohort();cv.setNumThreads(1);log=[]
    other=load(next(s for s in src if s['key']=='F09'))[3][-1]
    for s in src:
        if s['key'] not in ('F04','F06','F07','F11'):continue
        m,sel,ts,frames,live=load(s)
        for name,cls in [('V15.14',Ensemble),('V15.16',Bridge)]:
            tr=cls();tr.select(*sel);flt=Stabilizer('D7')
            for n,(g,z) in enumerate(frames):
                if live[n]['phase']=='ACTION' and live[n]['V15.14_state']!='LOCK' and live[n-1]['V15.14_state']=='LOCK':
                    x,y=map(round,(tr.x+(m['profile']['centroid'][0]-tr.roi[0])*tr.factor,tr.y+(m['profile']['centroid'][1]-tr.roi[1])*tr.factor))
                    twin=g.copy();dz=z.copy();dst=np.s_[y-17:y+17,x+19:x+53];origin=np.s_[y-17:y+17,x-17:x+17]
                    twin[dst]=g[origin];dz[dst]=z[origin];unknown=dz.copy();unknown[dst]=0
                    trials={'same':(g,z),'different':other,'noZ':(g,np.zeros_like(z)),'far':(g,np.full_like(z,.75)),
                            'empty':(np.full_like(g,50),np.zeros_like(z)),'duplicate':(twin,dz),'unmeasured_rival':(twin,unknown)}
                    for condition,pair in trials.items():
                        obj=copy.deepcopy(tr);f=copy.deepcopy(flt);locked=usable=bridged=0
                        for i in range(n,n+12):
                            e=obj.update(int(ts[i]),*pair);out=f.update(ts[i]/1e9,e.depth_m*1000 if e.depth_m else None,e.box,e.state=='LOCK',9,m['selection'])
                            if i==n:reason=e.reason;first=e.state;check=obj.diag.get('bridge_check')
                            locked+=int(e.state=='LOCK');usable+=int(out.state=='OUTPUT');bridged+=int(bool(obj.diag.get('bridge')))
                            if e.state!='LOCK':assert not e.box and not e.depth_m and out.state!='OUTPUT'
                        rec=dict(key=s['key'],frame=n+1,method=name,condition=condition,first=first,reason=reason,check=check,lock=locked,distance=usable,bridge=bridged)
                        log.append(rec)
                        if condition!='same' and (bridged or usable):print(rec,flush=True)
                e=tr.update(int(ts[n]),g,z);flt.update(ts[n]/1e9,e.depth_m*1000 if e.depth_m else None,e.box,e.state=='LOCK',9,m['selection'])
    write('controls',log);assert len(log)==84
    assert not any(a['bridge'] for a in log if a['condition']!='same')
    assert all(not r['distance'] and (r['condition']=='noZ' or not r['lock']) for r in log if r['method']=='V15.16' and r['condition']!='same')
    print('checked',len(log))
if __name__=='__main__':test()
