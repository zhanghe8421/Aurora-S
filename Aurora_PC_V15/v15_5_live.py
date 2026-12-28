"""V15.5: live SDK + unchanged TankFusion. Default = scene patch, NOT a known target."""
from v15_5_probe import acquire, save_json, png, np, cv, geometry, Counter, csv, sys, ROOT
from fusion import Config,depth_roi
from v15_4_tank import TankFusion
from dataclasses import asdict
import re

LO,HI=.25,3.0  # Test protocol only, not a sensor specification.

def usable(z):return z is not None and LO<=z<=HI

def choose(pair):
    ts,rgb,z,c=pair
    gray=rgb if rgb.ndim==2 else cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    h,w=z.shape
    candidates=[]
    for y in range(20,h-18,16):
        for x in range(24,w-23,16):
            r=gray[y-12:y+12,x-16:x+16]; contrast=float(r.std())
            if contrast<12:continue
            corners=cv.goodFeaturesToTrack(r,12,.02,3)
            if corners is None or len(corners)<3:continue
            zz=z[y-8:y+8,x-11:x+11]
            coverage=float(((zz>=LO)&(zz<=HI)).mean())
            score=coverage+.25*min(contrast/45,1)+.15*len(corners)/12-.15*np.hypot((x-w/2)/w,(y-h/2)/h)
            candidates.append((score,(x-16,y-12,x+16,y+12)))
    if not candidates:raise ValueError('无足够纹理，请放置图案标牌')
    for _,box in sorted(candidates,reverse=True)[:18]:
        m=depth_roi(z,c,box)
        if m['valid'] and usable(m['z_m']):return box,'texture_depth'
    return max(candidates)[1],'texture_only'


def stats(rows):
    out=dict(n=len(rows),states=Counter(a['state'] for a in rows),zones=Counter(a['zone'] for a in rows),
             boxes=sum(a['box'] is not None for a in rows),rejections=Counter(a['reason'] for a in rows if a['reason']),
             track_ms_p95=float(np.percentile([r['track_ms'] for r in rows],95)),
             mean_sub_6cm_fraction=float(np.mean([r['sub6'] for r in rows])))
    for k in ['axis','point','fixed','track']:
        raw=[r[k] for r in rows if r[k] is not None]; zz=np.array([v for v in raw if usable(v)])
        v={'local_valid':len(raw),'in_band':len(zz)}
        if len(zz):v.update(median_m=float(np.median(zz)),std_mm=float(zz.std()*1000),p05_p95_m=np.percentile(zz,[5,95]).tolist())
        out[k]=v
    return out


def run(option='auto'):
    manual=re.fullmatch(r'(\d+),(\d+),(\d+),(\d+)(:300)?',option)
    if not manual and option not in ('auto','auto:300'): raise ValueError('auto or x,y,right,bottom [:300]')
    duration=300 if option.endswith(':300') else None
    cfg=Config(); tracker=TankFusion(); rows=[]; start=None; initial=None; kind=None; folder=None
    def sample(out,i,pair):
        nonlocal start,initial,kind,folder
        folder=out; ts,rgb,z,cal=pair; h,w=z.shape
        a=tracker.step(pair,cfg)
        if i==1:
            start=ts
            initial,kind=(tuple(map(int,manual.groups()[:4])),'specified') if manual else choose(pair)
            tracker.select(a,initial)
            print('region',initial,kind,flush=True)
            save_json(out/'selection.json',dict(roi=initial,kind=kind,ts_ns=ts,config=asdict(cfg),band_m=[LO,HI],reference_z_m=None))
        else:
            x,y,r,b=initial
            _,_,cx,cy=geometry.validate(cal,z.shape)
            axis=geometry.measure(z,cal,(round(cx),round(cy)))
            point=geometry.measure(z,cal,((x+r)//2,(y+b)//2))
            fixed=depth_roi(z,cal,initial)
            m=a.m; t=m['z_m'] if m['valid'] and a.box else None
            reason=m.get('reason') or ('' if usable(t) else '不在本次试验距离区间')
            rows.append(dict(frame=i,ts_ns=ts,sec=(ts-start)*1e-9,box=a.box,state=a.state,zone=a.zone,score=a.score,
                axis=axis.get('z_m'),point=point.get('z_m'),fixed=fixed.get('z_m'),track=t,accepted=usable(t),reason=reason,
                az_deg=m.get('az_deg') if usable(t) else None,el_deg=m.get('el_deg') if usable(t) else None,
                range_m=m.get('range_m') if usable(t) else None,support=m.get('support'),track_ms=a.ms,sub6=float(np.mean((z>0)&(z<.06)))))
        if i in (1,91,181,271) or (duration and i%450==0):
            img=a.raw.copy();box=initial if i==1 else a.box
            png(out/f'raw_{i}.png',img);np.save(out/f'z_{i}.npy',z)
            for pct,col in [(44,(20,200,220)),(82,(30,80,255))]:
                u,v=round(w*(1-pct/100)/2),round(h*(1-pct/100)/2);cv.rectangle(img,(u,v),(w-u,h-v),col,1)
            if box:cv.rectangle(img,box[:2],box[2:],(40,255,50),2)
            label='INIT' if i==1 else f'{a.state} {a.zone} '+(f'Z {t:.3f}m' if usable(t) else 'Z --')
            cv.putText(img,label,(4,h-5),cv.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),3);cv.putText(img,label,(4,h-5),cv.FONT_HERSHEY_SIMPLEX,.48,(240,255,255),1)
            png(out/f'overlay_{i}.png',img)
    try:
        acquire('track300s' if duration else 'track270',None if duration else 271,sample,duration)
    finally:
        tracker.close()
        if rows:
            with (folder/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            summary=stats(rows);summary['windows']=[stats(rows[j:j+90]) for j in range(0,len(rows),90)]
            save_json(folder/'stats.json',summary)
            print({k:v for k,v in summary.items() if k!='windows'})
if __name__=='__main__':run(*sys.argv[1:])
