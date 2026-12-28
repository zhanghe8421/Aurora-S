import json, time, threading, traceback, hashlib
from unittest.mock import patch
from PIL import ImageGrab
from studio import Studio,tk,HERE,TANK,FISH
from gallery import GROUPS,FISHES,TANKS,Reader

root=tk.Tk();root.geometry("+8+30");root.attributes("-topmost",True);app=Studio(root,dest=HERE/'tests/multi');errors=[];report={}
root.report_callback_exception=lambda *args:errors.append(''.join(traceback.format_exception(*args)))
def wait(test=lambda:True,timeout=50):
    end=time.monotonic()+timeout
    while True:
        root.update()
        if errors:raise RuntimeError(errors)
        if not app.job and not app.queue and test():return
        if time.monotonic()>end:raise TimeoutError((app.note['text'],app.loading,[(t.n,t.error) for t in app.gallery.tiles] if app.gallery else None))
        time.sleep(.004)
def capture(key):
    root.update();x=root.winfo_rootx();y=root.winfo_rooty()
    img=ImageGrab.grab((x,y,x+root.winfo_width(),y+root.winfo_height()))
    img.save(HERE/'tests'/f'{key}.png')
    for t in app.gallery.tiles:
        c=t.canvas;l=c.winfo_rootx()-x;u=c.winfo_rooty()-y
        assert c.winfo_width()>350 and c.winfo_height()>180
        assert root.winfo_containing(l+x+30,u+y+30)==c,(x,y,l,u,str(c),str(root.winfo_containing(l+x+30,u+y+30)),img.getextrema())
        assert t.clock.winfo_ismapped() and t.menu_btn.winfo_ismapped()
        assert img.crop((l,u,l+c.winfo_width(),u+c.winfo_height())).convert('L').getextrema()[1]>30

def open_tile(i):
    g=app.gallery;wait(lambda:all(t.n>=0 for t in g.tiles));src=g.tiles[i].reader.source
    # A decoded preview can be ready before Windows has mapped its new Tk canvas.
    c=g.tiles[i].canvas
    wait(lambda:c.winfo_viewable() and c.winfo_width()>350 and c.winfo_height()>180 and
         root.winfo_containing(c.winfo_rootx()+60,c.winfo_rooty()+60)==c)
    assert g.tiles[i].image is not None and not g.tiles[i].error
    c.event_generate('<ButtonPress-1>',x=60,y=60,when='tail')
    c.event_generate('<ButtonRelease-1>',x=60,y=60,when='tail')
    wait(lambda:app.gallery is None and not app.loading)
    assert app.view and app.source==src,app.note['text']
    assert not app.playing and app.s.n==1
    return src
try:
    wait();app.gallery_btn.invoke();g=app.gallery
    assert g and not app.playing
    for key,name in zip(GROUPS,['mixed','tanks','fish']):
        g.buttons[key].invoke();wait(lambda:all(t.n>=6 for t in g.tiles))
        assert [t.reader.source for t in g.tiles]==GROUPS[key]
        assert len(set(hashlib.sha256(t.image.tobytes()).hexdigest() for t in g.tiles))==4
        g.pause_btn.invoke();wait(lambda:not any(t.job for t in g.tiles));ns=[t.n for t in g.tiles]
        until=time.monotonic()+.25;wait(lambda:time.monotonic()>until);assert [t.n for t in g.tiles]==ns
        report[name]=ns;capture(name);g.replay_btn.invoke();wait(lambda:all(0<=t.n<6 for t in g.tiles))
        assert g.playing
    root.geometry('980x620');wait(lambda:root.winfo_width()==980);capture('compact')
    g.buttons['混合'].invoke();wait(lambda:all(t.n>=1 for t in g.tiles))
    with patch('gallery.filedialog.askopenfilename',return_value=TANKS[2]):g.tiles[1].local()
    wait(lambda:g.tiles[1].n>=1);assert g.tiles[1].reader.source==TANKS[2]
    g.tiles[1].set_source(str(HERE/'missing.mp4'));wait(lambda:g.tiles[1].error)
    assert not g.tiles[0].error;g.tiles[1].set_source(TANKS[1]);open_tile(1);assert app.s.state=='READY'
    app.gallery_btn.invoke();open_tile(0);assert app.s.state=='LOCK'
    app.rec_btn.invoke();wait();app.gallery_btn.invoke();assert not app.gallery and app.s.rec
    app.rec_btn.invoke();wait();assert not app.s.rec
    report['first_frame_detections']={}
    for i in range(4):
        app.gallery_btn.invoke();app.gallery.buttons['鱼群'].invoke();src=open_tile(i)
        assert app.mode=='fish' and len(app.s.rows)>0
        report['first_frame_detections'][src]=len(app.s.rows)
        chosen=False
        for r in app.s.rows:
            x,y=(r[0]+r[2])/2,(r[1]+r[3])/2
            if sum(a<=x<=c and b<=y<=d for a,b,c,d,*_ in app.s.rows)!=1:continue
            l,u,w,h,W,H=app.mapping
            for e in ('<Button-1>','<ButtonRelease-1>'):app.canvas.event_generate(e,x=l+round(x*w/W),y=u+round(y*h/H))
            wait()
            if app.s.state=='LOCK':chosen=True;break
        assert chosen
        app.step_btn.invoke();wait();assert app.s.n==2
    app.gallery_btn.invoke();app.gallery.back.invoke();wait();assert app.s.n==2 and not app.gallery
    app.gallery_btn.invoke();wait(lambda:all(t.n>0 for t in app.gallery.tiles))
finally:
    app.quit();root.mainloop()
assert not errors and not any(t.name.startswith('preview') for t in threading.enumerate())
report['loops']={}
for src in TANKS+FISHES:
    r=Reader(src)
    try:
        _,a=r.read(0);end,b=r.read((r.total-.5)/r.fps);start,c=r.read((r.total+.2)/r.fps)
        assert end==r.total-1 and start==0 and a.tobytes()==c.tobytes() and a.tobytes()!=b.tobytes()
        report['loops'][src]=r.total
    finally:r.close()
report['passed']=True
(HERE/'tests/multi.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(report)
