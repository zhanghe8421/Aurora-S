"""Offline Tk input + MFT25 images + explicitly synthetic constant 1 m depth for wiring only."""
import tkinter as tk
import traceback,json,time,threading
import console
from stream import Session,now
from fusion import AB,device,engine,cv,np

def run():
    paused=threading.Event()
    def source(ip,stop,emit):
        cal=json.loads((AB/'demo_calibration.json').read_text(encoding='utf-8-sig'))['depth_calib']
        z=np.ones((224,416),np.float32)
        frames=[cv.cvtColor(cv.resize(engine.fish_frame(engine.FISH,i),(416,224),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB) for i in range(8)]
        i=0
        while not stop.wait(.075):
            if paused.is_set():continue
            ts=time.monotonic_ns();emit('aligned',device.matched(ts,ts,z,frames[i%8],cal));i+=1
    console.Session=lambda *args:Session(*args,source=source)
    root=tk.Tk();root.attributes('-alpha',0.0);errors=[]
    root.report_callback_exception=lambda *e:errors.append(''.join(traceback.format_exception(*e)))
    a=console.App(root,'OFFLINE_FAKE_DEPTH');a.fish.invoke()
    def wait(fn,n=45):
        end=now()+n
        while now()<end:
            root.update();time.sleep(.008)
            if a.s.error or errors: raise AssertionError((a.s.error,errors))
            if fn():return
        raise AssertionError((a.s.message,a.s.tip,a.lock['text']))
    try:
        wait(lambda:a.shown and len(a.shown[0].rows)>1)
        X,Y,W,H=a.rect
        for x,y,r,b,tid,score,cls in sorted(a.shown[0].rows,key=lambda t:-t[5]):
            u,v=int((x+r)/2),int((y+b)/2)
            if min(r-x,b-y)>12 and sum(t[0]<=u<t[2] and t[1]<=v<t[3] for t in a.shown[0].rows)==1:break
        else:raise AssertionError('no unambiguous fish')
        a.c.event_generate('<Button-1>',x=X+round((u+.5)*W/416),y=Y+round((v+.5)*H/224))
        wait(lambda:a.shown and a.shown[0].tid==tid and a.shown[0].m['valid'],5)
        assert a.shown[0].m['z_m']==1 and '1.000' in a.z['text']
        paused.set();wait(lambda:a.shown is None,3);assert '—' in a.range['text'] and 'HOLD' in a.zone['text']
        paused.clear();wait(lambda:a.shown,4);assert a.shown[0].tid is None and not a.shown[0].m['valid']
        print('Offline click ID',tid,'synthetic depth routing / stale hold / resume unselected OK',a.s.path)
    finally:
        a.close();a.s.worker.join();root.destroy()
if __name__=='__main__':run()

