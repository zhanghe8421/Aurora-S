"""Read-only B1 lateral capture. Store exact rectified images + float32 depth, not robot commands."""
import sys, csv, json, shutil, math
from datetime import datetime
from dataclasses import asdict
from v15_5_probe import ROOT, acquire, save_json, geometry, cv, np, png
from v15_4_tank import TankFusion
from fusion import Config,depth_roi,ScalePatch
from v15_5_live import LO,HI

BASE=ROOT/'results'/'v15_5b'
ROI=(201,40,233,77)

def instrument(tracker,pair,cfg):
    info={k:None for k in ('peak','rival','margin','limit','gate_x','gate_y','radius','step_px','peak_gate','decision')}
    def trace(frame,event,res):
        if event!='return' or frame.f_code is not ScalePatch.update.__code__ or not res:return
        d=frame.f_locals; patch=d['self']; info.update(decision=res[1],gate_x=patch.cx,gate_y=patch.cy,radius=patch.radius)
        if 'rival' not in d: return
        peak=d['peak']; rival=d['rival']; step=math.dist(d['pos'],(d['cx'],d['cy'])); gate=.68 if d['k']==prev else .74
        info.update(peak=peak,rival=rival,margin=peak-rival,limit=d['limit'],step_px=step,peak_gate=gate)
        if res[1]=='SEARCH':info['decision']='/'.join(s for s,t in [('motion',step>d['limit']),('score',peak<gate),('margin',peak-rival<.06)] if t) or 'search'
    prev=getattr(tracker.patch,'index',None); old=sys.getprofile()
    try:
        sys.setprofile(trace); a=tracker.step(pair,cfg)
    finally:sys.setprofile(old)
    return a,info

def capture(duration):
    folder=BASE/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_B1_lateral');folder.mkdir(parents=True)
    if shutil.disk_usage(folder).free<5e9:raise RuntimeError('Need 5GB free')
    print(folder,flush=True); tr=TankFusion(); cfg=Config(); start=None; w=None
    with (folder/'frames.csv').open('w',newline='',encoding='utf-8-sig') as log,(folder/'rgb.u8').open('wb') as images,(folder/'z.f32').open('wb') as depths:
        def process(out,i,pair):
            nonlocal start,w
            ts,img,z,c=pair
            assert img.dtype==np.uint8 and z.dtype==np.float32 and z.shape==(224,416)
            fixed=depth_roi(z,c,ROI);fx,fy,cx,cy=geometry.validate(c,z.shape)
            axis=geometry.measure(z,c,(round(cx),round(cy)))
            if i==1:
                start=ts
                save_json(folder/'protocol.json',dict(roi=ROI,reference_m=None,reported_approx_m=None,probe='20261223_103826_726533_probe',selection='central connected patch with texture and consistent depth; not OCR',coverage_band_m=[.32,.48],tracker='V15.4 raw SDK depth, no trial window',config=asdict(cfg),rgb_shape=img.shape,z_shape=z.shape,calibration=c,session=str(out),duration_s=duration,original_window=[LO,HI]))
                if not fixed['valid'] or not .25<=fixed['z_m']<=.60:raise ValueError('B1 patch changed; recheck placement before test.')
            a,diag=instrument(tr,pair,cfg)
            if i==1:tr.select(a,ROI)
            m=a.m; box=a.box; x,y,r,b=ROI; crop=z[y:b,x:r]
            row=dict(frame=i,ts_ns=ts,sec=(ts-start)*1e-9,state=a.state if i>1 else 'INIT',zone=a.zone,box=json.dumps(box),score=a.score,method=m.get('method'),inliers=m.get('inliers'),reason=m.get('reason'),axis=axis.get('z_m'),fixed=fixed.get('z_m'),fixed_support=fixed.get('support'),coverage_32to48cm=float(np.mean((crop>=.32)&(crop<=.48))),track=m.get('z_m') if m['valid'] and box else None,range_m=m.get('range_m'),az_deg=m.get('az_deg'),el_deg=m.get('el_deg'),support=m.get('support'),delta_z=m.get('delta_z_m'),delta_xyz=m.get('delta_xyz_m'),**diag)
            if i==1:w=csv.DictWriter(log,fieldnames=list(row));w.writeheader()
            images.write(img.tobytes());depths.write(z.tobytes());w.writerow(row)
            if i%14==1:
                log.flush();images.flush();depths.flush();print(i,row['state'],row['track'],row['margin'],flush=True)
                if i==1:png(folder/'first.png',a.raw)
        try:session=acquire('bench_B1_lateral',None,process,duration)
        finally:tr.close()
    shutil.copyfile(session/'session.json',folder/'session.json')

if __name__=='__main__':capture(int(sys.argv[1]) if len(sys.argv)>1 else 300)
