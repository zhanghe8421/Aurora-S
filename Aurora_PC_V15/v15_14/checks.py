"""Counterfactual interruptions during E08 assistance, not independent trials."""
from pathlib import Path
import copy,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_14.evaluate import inputs, v, Audit, cv, np, write, check, OUT, NEW, OLD, Counter
from v15_11.evaluate import Stabilizer


def main():
    cv.setNumThreads(1)
    assert check()=={r['file']:r['sha256'] for r in v.records.rows(OUT/'versions.csv')}
    src=inputs();s=next(s for s in src if s['key']=='E08' and s['n']==427)
    _,sel,ts,frames,_=v.load(s)
    other=next(s for s in src if s['key']=='E07');sub=v.load(other)[3][-1]
    results=[]
    for name,model in [(OLD,v.Texture()),(NEW,Audit())]:
        model.select(*sel)
        for n in range(168):
            if n in (136,149,160):
                g,z=frames[n];assert model.state=='LOCK'
                tests={'real':(g,z),'replacement_E07':sub,'flat':(np.full_like(g,90),z),
                    'missing_depth':(g,np.zeros_like(z)),'far':(g,np.full_like(z,.70)),
                    'missing_image_depth':(np.zeros_like(g),np.zeros_like(z))}
                dual=g.copy();dual_z=z.copy()
                dual[42:87,249:288]=g[42:87,207:246];dual_z[42:87,249:288]=z[42:87,207:246]
                tests['duplicate']=(dual,dual_z)
                for case,pair in tests.items():
                    t=copy.deepcopy(model);flt=Stabilizer('D7');states=[];outputs=0;assists=0;first=''
                    for j in range(n,n+15):
                        e=t.update(int(ts[j]),*pair);states.append(e.state)
                        if j==n:first=e.reason
                        assists+=int(bool(t.diag.get('witness')))
                        f=flt.update(int(ts[j])/1e9,None if e.depth_m is None else 1000*e.depth_m,e.box,e.state=='LOCK',9,1)
                        outputs+=int(f.state=='OUTPUT')
                        if e.state!='LOCK':assert e.depth_m is None and e.box is None and f.state!='OUTPUT'
                    results.append(dict(method=name,seed_frame=n+1,case=case,first=first,locks=states.count('LOCK'),assists=assists,candidates=outputs,end=states[-1]))
            model.update(int(ts[n]),*frames[n])
    write('controls',results)
    for r in results:
        if r['method']==NEW:print(r)
    for r in results:
        if r['method']==NEW and r['case']!='real':assert r['assists']==r['locks']==r['candidates']==0,r
    # Loss is not a continuation. Suppress the main target and ensure strict recovery.
    a=Audit();a.select(*sel)
    for j in range(136):a.update(int(ts[j]),*frames[j])
    g,z=frames[136];e=a.update(int(ts[136]),np.zeros_like(g),np.zeros_like(z));assert e.state!='LOCK'
    for j in range(137,140):
        e=a.update(int(ts[j]),*frames[j]);assert e.state!='LOCK' and not a.diag.get('witness')
    a.select(*sel);assert a.streak==0 and a.last_observation is None
    try:a.update(sel[0],*frames[0]);raise AssertionError('non-monotonic time accepted')
    except ValueError:pass
    assert a.update(sel[0]+900000000,*frames[0]).state=='RESELECT'
    try:a.select(sel[0],sel[1],np.zeros_like(sel[2]),sel[3]);raise AssertionError('bad selection accepted')
    except ValueError:assert a.state=='IDLE'
    print('PASS')
if __name__=='__main__':main()
