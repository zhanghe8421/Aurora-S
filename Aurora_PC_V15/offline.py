"""Offline checks only. No fake depth on recorded fish/tank RGB."""
from fusion import *
import json
from datetime import datetime

def check():
    out={}
    g=Guard()
    stages=[g.update(b,100,100,44,82) for b in [None,(40,40,60,60),(67,40,77,60),(81,40,91,60)]+[(40,40,60,60)]*3]
    assert stages==['HOLD','CENTER','WEAK','STRONG','STRONG','STRONG','CENTER']
    out['guard_synthetic']=stages
    folder=next((AB/'runs').glob('20261221_090646*_TARGET_LIVE'))
    cal=json.loads((folder/'session.json').read_text(encoding='utf-8-sig'))['calibration']
    depth=np.load(folder/'depth_only.npz')['z']
    out['air_depth_replay']={'source':folder.name,'n':len(depth),'point_219_58_valid':sum(geometry.measure(z,cal,(219,58))['valid'] for z in depth),
        'roi_209_48_229_68_valid':sum(depth_roi(z,cal,(209,48,229,68))['valid'] for z in depth)}
    z=np.ones_like(depth[0]); b=(180,40,260,120)
    assert depth_roi(z,cal,b)['valid']
    z[78:83,218:223]=np.nan
    assert depth_roi(z,cal,b)['valid'] and depth_roi(z,cal,b)['u']!=None
    z[:,221:]=3
    assert not depth_roi(z,cal,b)['valid']
    z[:]=0
    assert not depth_roi(z,cal,b)['valid']
    try: device.matched(1,2,z,z,cal)
    except ValueError: pass
    else: raise AssertionError('timestamp mismatch')
    f=Fusion(25)
    try:
        cap=cv.VideoCapture(engine.TANK)
        n=0
        for i in range(40):
            ok,raw=cap.read(); assert ok
            rgb=cv.cvtColor(cv.resize(raw,(416,224),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
            a=f.step((i*40000000,rgb,None,None),Config())
            if i==0: f.select(a,(135,104,165,123))
            if a.state=='LOCK': n+=1
            assert not a.m['valid']
        cap.release()
        out['tank_fixture_resized']={'post_selection':39,'lock':n};assert n>0
        f.reset();counts=[];target=None;locks=updates=changes=0
        for i in range(40):
            raw=cv.resize(engine.fish_frame(engine.FISH,i),(416,224),interpolation=cv.INTER_AREA)
            rgb=cv.cvtColor(raw,cv.COLOR_BGR2RGB)
            a=f.step((i*40000000,rgb,None,None),Config('fish',5<=i<35))
            counts.append(len(a.rows))
            updates+=int(a.updated)
            if a.cfg.udcp: changes+=int(np.any(a.rgb!=rgb))
            else: assert np.array_equal(a.rgb,rgb)
            if target is None:
                for x,y,r,b,tid,score,cls in sorted(a.rows,key=lambda t:-t[5]):
                    try: f.select(a,((x+r)/2,(y+b)/2,0,0))
                    except ValueError: continue
                    target=(i,tid); break
            locks+=int(a.state=='LOCK')
            assert not a.m['valid']
        out['BT001_1502_1541_resized']={'n':len(counts),'track_boxes':sum(counts),'selection_index0_id':target,'lock':locks,'enhanced_changed':changes,'udcp_updates':updates,'device':str(f.student.dev),'yolo':str(f.yolo.device)}
        assert target is not None and locks and updates==15 and changes==30
        from types import SimpleNamespace
        raw=np.random.default_rng(3).integers(0,255,(24,24,3),dtype=np.uint8)
        row=(0,0,20,20,7,.9,0)
        f.select(SimpleNamespace(raw=raw,rows=[row],cfg=Config('fish'),ts=-1),(10,10,0,0))
        assert f.locate(0,raw,[])[0] is None and f.state=='SEARCH'
        assert f.locate(1,raw,[row])[0] is None and f.state=='CONFIRM'
        assert f.locate(2,raw,[row])[0] and f.state=='LOCK'
        f.locate(3,raw,[]);assert f.locate(2000000004,raw,[row])[0] is None and f.state=='RESELECT'
    finally: f.close()
    dest=HERE/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f_OFFLINE');dest.mkdir(parents=True)
    text=json.dumps(out,ensure_ascii=False,indent=2); print(text);(dest/'checks.json').write_text(text,encoding='utf-8')

if __name__=='__main__':check()

