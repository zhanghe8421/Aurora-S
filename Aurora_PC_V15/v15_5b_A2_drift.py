"""Verify per-site depth changes against the actual tracker sampling policy, including partial support."""
from v15_5b_A2_review import BASE,load,csv,np,sys,save_json,depth_roi
from itertools import product

def run(name):
    root=BASE/name; s=load(root/'audit.json'); meta=load(root/'protocol.json'); n=s['n']
    assert meta['roi']==[208,54,244,78] and s['same_roi']==n
    z=np.memmap(root/'z.f32',mode='r',dtype=np.float32,shape=(n+1,*meta['z_shape']))[1:]
    with (root/'sampling.csv').open(encoding='utf-8-sig') as f: samples=list(csv.DictReader(f))
    with (root/'frames.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    t=np.array([float(r['sec']) for r in rows]);assert len(t)==n+1
    gaps=[dict(frame=int(i+2),time_s=t[i+1],gap_ms=1000*(t[i+1]-t[i])) for i in np.flatnonzero(np.diff(t)>.150)]
    stats=[];patches=[];sites=list(product((217,226,235),(60,66,72)))
    for x,y in sites:
        b=z[:,y-2:y+3,x-2:x+3].astype(float);b[~np.isfinite(b)|(b<=0)]=np.nan
        patches.append(1000*np.nanmedian(b,axis=(1,2)))
    a=np.array(patches); partial=[]
    for i,r in enumerate(samples):
        if int(r['accepted_points'])==9:continue
        pts=depth_roi(z[i],meta['calibration'],meta['roi'])['points']
        for p in pts:
            if p['status']!='in':
                a[sites.index((p['u'],p['v'])),i]=np.nan
                partial.append(dict(frame=i+2,**p))
    assert np.all(np.isfinite(a).sum(axis=0)==[int(r['accepted_points']) for r in samples])
    c=a[4];assert np.allclose(c,[1000*float(r['reported_m']) for r in samples],rtol=0,atol=1e-5)
    assert np.allclose(np.nanmedian(a,axis=0),[1000*float(r['median_m']) for r in samples],rtol=0,atol=1e-5)
    for (x,y),v in zip(sites,a):
        start=np.nanmedian(v[t[1:]<60]);end=np.nanmedian(v[t[1:]>=240]);stats.append(dict(x=x,y=y,n=np.isfinite(v).sum(),minute1_mm=start,minute5_mm=end,change_mm=end-start,sd_mm=np.nanstd(v)))
    info=dict(points=stats,gaps=gaps,partial=partial,median_abs_step_mm=np.median(abs(np.diff(c))),p95_abs_step_mm=np.percentile(abs(np.diff(c)),95))
    save_json(root/'drift.json',info);print(info)
if __name__=='__main__':run(sys.argv[1])
