"""Integration tests: real Fusion, simulated tracks and depths, no network."""
import json
from fusion import AB,Config,Fusion,cv,np


def test_case(scenario):
    rng=np.random.default_rng(17)
    tile=rng.integers(20,225,(30,30),dtype=np.uint8)
    im=np.full((224,416),90,np.uint8);im[90:120,190:220]=tile
    z=np.ones((224,416),np.float32)
    cal=json.loads((AB/'demo_calibration.json').read_text('utf-8-sig'))['depth_calib']
    f=Fusion(15);cfg=Config('fish',cross=scenario!='off');row=lambda i:(190,90,220,120,i,.92,0)
    def tick(t,rows,depth=z):
        f.detect=lambda bgr:rows
        a=f.step((t*70_000_000,im,depth,cal),cfg)
        if not a.box:assert a.zone=='HOLD' and not a.m['valid']
        return a
    try:
        f.select(tick(0,[row(3)]),(205,105,205,105));a=tick(1,[row(3)])
        assert a.state=='LOCK' and a.m['valid'];uid=a.m['user_target'];first=f.identity.first
        if scenario=='conflict':
            im[90:120,190:220]=255
            a=tick(2,[row(3)]);assert a.state=='SEARCH' and not a.box
            assert f.identity.first is first and len(f.identity.bank)==1
            im[90:120,190:220]=tile
            assert tick(3,[row(3)]).state=='CONFIRM';assert tick(4,[row(3)]).state=='LOCK'
        elif scenario=='ambiguous':
            for t in range(2,8):
                assert not tick(t,[row(8),row(9)]).box
            assert f.identity.history==[3]
        elif scenario=='timeout':
            for t in range(2,33):a=tick(t,[])
            assert a.state=='RESELECT' and not tick(33,[row(3)]).box
        else:
            assert tick(2,[]).state=='SEARCH'
            depth=z*2 if scenario=='depth' else None if scenario=='missing' else z
            assert not tick(3,[row(9)],depth).box and not tick(4,[row(9)],depth).box
            a=tick(5,[row(9)],depth)
            if scenario=='depth':
                assert a.state=='RESELECT' and not a.box and a.tid==3
            elif scenario=='off':assert not a.box and a.tid==3
            else:
                assert a.state=='LOCK' and a.tid==9 and a.m['user_target']==uid
                assert a.m['valid']==(scenario!='missing') and f.identity.history==[3,9]
        f.clear();assert f.identity is None and f.tid is None
        f.select(tick(35,[row(3)]),(205,105,205,105));assert f.identity.uid!=uid
    finally:f.close()

if __name__=='__main__':
    for scenario in ('switch','off','conflict','ambiguous','timeout','depth','missing'):
        test_case(scenario);print(scenario,'OK')
