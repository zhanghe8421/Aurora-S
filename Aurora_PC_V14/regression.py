"""Deterministic regression, historical C metadata replay and synthetic GT only."""
from fusion import *
from sampling import Trial
from datetime import datetime
from types import SimpleNamespace
import csv,json

def run():
    folder=HERE/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f_SAFETY');folder.mkdir(parents=True)
    out={}
    src=next((HERE.parent/'Aurora_PC_V13C'/'runs').glob('20261221_100200_*/frames.csv'))
    rows=[r for r in csv.DictReader(src.open(encoding='utf-8-sig')) if r['selected']][:28]
    gate=Spatial();decision=[]
    for r in rows:
        box=None;m=invalid('missing')
        if r['valid']=='1':
            box=[float(r[k]) for k in ['x1','y1','x2','y2']]
            z=float(r['z_m']);az=math.radians(float(r['az_deg']));el=math.radians(float(r['el_deg']))
            m=dict(valid=True,x_m=z*math.tan(az),y_m=-z*math.tan(el)/math.cos(az),z_m=z)
        result,block=gate.check(int(r['ts_ns']),box,m)
        decision.append((r['state'],r['z_m'],result['valid'],block))
    assert sum(k[2] for k in decision)==25 and decision[-1][-1]
    out['C_metadata_not_image_replay']={'file':str(src),'last4':decision[-4:]}
    gate=Spatial();box=(0,0,24,24)
    states=[gate.check(i*70000000,box,dict(valid=True,x_m=0,y_m=0,z_m=z))[0]['valid'] for i,z in enumerate([1,2,1,2,2,2])]
    assert states==[True,False,True,False,False,True];out['spike_and_step']=states
    g=Guard();a=Approach();times=[]
    for i in range(4):
        x=145+58*i;b=(x,96,x+24,120);t=a.estimate(i*70000000,b,416,224)
        times.append((t,g.update(b,416,224,44,82,t is not None and t<=.3)))
    assert times[-1][1]=='STRONG' and Guard().update(b,416,224,44,82)=='WEAK'
    assert a.estimate(280000000,None,416,224) is None
    out['synthetic_approach']=times
    trial=Trial(folder);a=SimpleNamespace(ts=0,state='LOCK',box=box,cfg=Config(),tid=1)
    for value in ('nan','0','inf','-2','abc'):
        try:trial.begin(value,a)
        except ValueError:continue
        raise AssertionError('bad reference accepted')
    trial.begin('1.0',a)
    for i in range(90):
        a.ts+=70000000;a.m=dict(valid=i%3!=0,z_m=1.01 if i%3==1 else .99);trial.push(a);trial.push(a)
    r=trial.last_report;assert r['valid']==60 and abs(r['mae_mm']-10)<.001 and abs(r['bias_mm'])<.001
    out['synthetic_error_test']={k:v for k,v in r.items() if k not in ('rows','config')}
    trial.begin('',a);a.tid=2;a.ts+=70000000;trial.push(a);assert trial.last_report['aborted']
    cal=json.loads((AB/'demo_calibration.json').read_text(encoding='utf-8-sig'))['depth_calib']
    z=np.ones((224,416),np.float32);z[:,210:]=2
    m=depth_roi(z,cal,(172,80,244,144));assert not m['valid'] and len(m['points'])==9
    out['edge_status']=[p['status'] for p in m['points']]
    for case in ['ambiguous','occluded','persistent']:
        for flow in (False,True):
            f=Fusion();cfg=Config(flow=flow);rec=[]
            tile=np.random.default_rng(67).integers(0,255,(24,24),dtype=np.uint8)
            try:
                for i in range(31):
                    im=np.full((224,416),112,np.uint8);x=114+i;y=100
                    visible=not (case=='occluded' and 8<=i<=11)
                    if visible:im[y:y+24,x:x+24]=tile
                    if (case=='persistent' and i>=8) or (case=='ambiguous' and 8<=i<=11):im[y:y+24,x+30:x+54]=tile
                    a=f.step((i*70000000,im,None,None),cfg)
                    if not i:f.select(a,(x,y,x+24,y+24));continue
                    rec.append((a.state,a.m['method'],bool(a.box and visible and math.dist(a.box[:2],(x,y))<=1),bool(a.box)))
            finally:f.close()
            out[case+('_D' if flow else '_base')]=dict(n=len(rec),correct=sum(r[2] for r in rec),false=sum(r[3] and not r[2] for r in rec),pause=sum(not r[3] for r in rec),assist=sum(r[1]=='光流辅助' for r in rec))
            assert not any(r[3] and not r[2] for r in rec)
    assert out['ambiguous_D']['correct']>out['ambiguous_base']['correct'] and out['persistent_D']['assist']<=6
    text=json.dumps(out,ensure_ascii=False,indent=2);print(text);(folder/'checks.json').write_text(text,encoding='utf-8')
if __name__=='__main__':run()
