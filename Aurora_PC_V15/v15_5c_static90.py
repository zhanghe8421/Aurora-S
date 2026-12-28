"""90 measured frames after one selection frame. Usage: A01,300,x,y,r,b,probe_dir"""
from v15_5_probe import acquire,save_json,png,ROOT,np,cv,csv,sys,Counter
from v15_5_live import TankFusion,Config,asdict,LO,HI
from v15_5_console import filter_depth
import re

def run(arg):
    label,mm,x,y,r,b,probe=arg.split(',');assert re.fullmatch('[AB]0[123]',label)
    box=tuple(map(int,(x,y,r,b))); x,y,r,b=box;assert 0<=x<r<=416 and 0<=y<b<=224
    base=ROOT/'results'/'v15_5'/probe; pre=cv.imdecode(np.fromfile(str(base/'frame_90.png'),np.uint8),0)[y:b,x:r]
    cfg=Config(mode='roi',flow=True,scale=True,predict=False,udcp=False,spatial=True,inner=44,outer=82)
    tr=TankFusion();rows=[];images=[];depths=[]; stamps=[]; checks=[]
    def cb(out,i,pair):
        ts,rgb,z,c=pair
        if i>91:return
        a=tr.step((ts,rgb,filter_depth(z),c),cfg); stamps.append(ts); images.append(a.raw.copy());depths.append(z.copy())
        gray=cv.cvtColor(a.raw,cv.COLOR_BGR2GRAY)[y:b,x:r];match=float(cv.matchTemplate(gray,pre,cv.TM_CCOEFF_NORMED)[0,0]);checks.append(match)
        if i==1:
            save_json(out/'protocol.json',dict(label=label,case_mm=float(mm),reference_z_m=None,reference_method='reported enclosure front to box front; not optical center',roi=box,probe=probe,pre_match=match,config=asdict(cfg),z_band_m=[LO,HI],frames=90,init_frames=1,selection='central textured patch with depth coverage, no object recognition'))
            if match<.70:raise ValueError('Scene changed since probe')
            tr.select(a,box);return
        m=a.m;valid=bool(a.box is not None and m['valid']); row=dict(frame=i-1,ts_ns=ts,state=a.state,zone=a.zone,box=list(a.box) if a.box is not None else None,valid=valid,score=a.score,probe_match=match,support=m.get('support'),reason=m.get('reason',''))
        for k in ['z_m','range_m','az_deg','el_deg']:row[k]=m.get(k) if valid else None
        rows.append(row)
    out=acquire('V155C_'+label,91,cb)
    assert len(rows)==90
    np.savez_compressed(out/'raw.npz',bgr=np.array(images),z=np.array(depths),ts_ns=np.array(stamps))
    with (out/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for i in [1,45,90]:
        im=images[i].copy();rr=rows[i-1];bb=rr['box']
        if bb:cv.rectangle(im,tuple(bb[:2]),(bb[2]-1,bb[3]-1),(0,255,0),1)
        png(out/f'roi_{i}.png',im)
    v=[q for q in rows if q['valid']]; zz=np.array([q['z_m']*1000 for q in v]);steps=[1000*abs(t['z_m']-s['z_m']) for s,t in zip(rows,rows[1:]) if s['valid'] and t['valid']]
    result=dict(label=label,case_mm=float(mm),reference_z_m=None,frames=len(rows),valid=len(v),states=Counter(q['state'] for q in rows),zones=Counter(q['zone'] for q in rows),support=Counter(q['support'] for q in rows),same_box=sum(q['box']==list(box) for q in rows),minimum_probe_match=min(checks),seconds=(stamps[-1]-stamps[1])*1e-9)
    if v: result.update(z_mm_median=np.median(zz),z_mm_mean=zz.mean(),z_mm_sd=zz.std(),z_mm_p05_p95=np.percentile(zz,[5,95]).tolist(),range_mm_median=1000*np.median([q['range_m'] for q in v]),max_step_mm=max(steps,default=None),az_deg_median=np.median([q['az_deg'] for q in v]),el_deg_median=np.median([q['el_deg'] for q in v]))
    save_json(out/'summary.json',result);print(result)
if __name__=='__main__':run(sys.argv[1])
