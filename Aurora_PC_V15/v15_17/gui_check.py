from demo import Demo,tk,cv,ROOT
from unittest.mock import patch
from fusion import device
import traceback,json

def check():
    cv.setNumThreads(1);root=tk.Tk();root.attributes('-alpha',0);errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    ui=Demo(root);root.update();results=[]
    try:
        for scene in (3,5,8,10):
            ui.scene.current(scene);ui.scene.event_generate('<<ComboboxSelected>>');root.update()
            assert ui.meta['case']==f'F{scene+1:02}'
            x,y,r,b=ui.seed[-1];u,v=(x+r)//2,(y+b)//2
            for tag in ('click','box'):
                ui.reset();root.update()
                l,t,a,d=(u,v,u,v) if tag=='click' else (x,y,r-1,b-1)
                ui.c.event_generate('<ButtonPress-1>',x=l*2,y=t*2)
                ui.c.event_generate('<B1-Motion>',x=a*2,y=d*2)
                ui.c.event_generate('<ButtonRelease-1>',x=a*2,y=d*2);root.update()
                assert ui.tr and ui.timer,errors
                ui.pause();assert ui.timer is None;ui.pause();assert ui.timer
                for _ in range(17):ui.stop();ui.step()
                assert ui.tr.model and ui.tr.state=='LOCK'
                results.append((ui.meta['case'],tag,ui.tr.selection['selected']))
                if scene==8 and tag=='click':
                    for _ in range(90):ui.stop();ui.step()
                    assert ui.tr.state=='SEARCH'
            if scene==5:
                ui.reset();ui.begin((u+4,v));assert ui.tr is None and ui.timer is None
        assert not errors,errors
    finally:ui.close()
    print('PASS',results);(ROOT/'results/v15_17/gui.json').write_text(json.dumps(results))
if __name__=='__main__':
    with patch.object(device,'capture',side_effect=AssertionError('no capture')),patch.object(device,'bind',side_effect=AssertionError('no SDK')):check()
