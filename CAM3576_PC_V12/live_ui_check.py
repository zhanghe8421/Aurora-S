from studio import Studio,tk,HERE,TANK,cv
import time,json,traceback
from live_check import run

def exercise(url,pub,publish):
    root=tk.Tk();app=Studio(root,dest=HERE/'tests/live_gui');s=app.s
    errors=[];report={}
    root.report_callback_exception=lambda *args:errors.append(''.join(traceback.format_exception(*args)))
    def wait(fn,timeout=35):
        t=time.perf_counter()
        while True:
            root.update()
            if errors:raise RuntimeError(errors)
            if fn():return
            if time.perf_counter()-t>timeout:raise TimeoutError((app.note['text'],s.n,app.playing))
            time.sleep(.001)
    def quiet():return not app.queue and not app.job
    try:
        wait(quiet);app.gallery_btn.invoke();app.gallery.perf_btn.invoke()
        assert not app.gallery and app.dialog.winfo_exists()
        app.live_mode.set('fish');app.url.insert(0,url);app.open_rtsp.invoke()
        wait(lambda:app.playing and s.live and s.n>5)
        app.check.invoke();wait(lambda:s.n>18 and s.enh and s.rows)
        assert url not in app.info['text']
        cap=s.cap
        def visible():
            for r in app.view[1]:
                x,y=(r[0]+r[2])/2,(r[1]+r[3])/2
                if sum(a<=x<=c and b<=y<=d for a,b,c,d,*_ in app.view[1])==1:
                    l,u,w,h,W,H=app.mapping
                    for e in ('<Button-1>','<ButtonRelease-1>'):app.canvas.event_generate(e,x=l+round(x*w/W),y=u+round(y*h/H))
                    return True
        wait(visible);wait(lambda:app.playing and s.selected is not None)
        report['selected']=s.selected
        app.rec_btn.invoke();wait(lambda:app.rec_btn['text']=='停止录制');folder=s.rec.path
        wait(lambda:app.view[0] is not None and len(app.stamps)==25)
        marks=[];refresh=app.refresh
        def timed(cmd,result):
            refresh(cmd,result)
            if cmd=='next_frame' and result:marks.append((time.perf_counter(),s.drops))
        app.refresh=timed;wait(lambda:len(marks)>=121)
        assert s.options.interval==1 and s.enh and s.mode=='fish' and not s.detect_v6
        report.update(fps=round(120/(marks[120][0]-marks[0][0]),2),frames=120,dropped=marks[120][1]-marks[0][1])
        g=s.generation;pub.terminate();pub.wait();time.sleep(.18);publish()
        wait(lambda:s.generation>g and app.view[4]==s.interruptions and s.selected is None)
        app.perf_btn.invoke();app.disconnect.invoke();wait(lambda:quiet() and not app.loading)
        assert not s.live and s.source==TANK and not cap.thread.is_alive() and not s.rec
        d=json.loads((folder/'summary.json').read_text());assert d['source']=='RTSP'
        c=cv.VideoCapture(str(folder/'tracked.mp4'));n=0
        while c.read()[0]:n+=1
        c.release();assert d['frames']==n and n>=121
        report.update(reconnected=True,disconnected=True,decoded=n,folder=folder.name)
        print(report);(HERE/'tests'/'live_gui.json').write_text(json.dumps(report,indent=2))
        (folder/'performance.json').write_text(json.dumps(report,indent=2))
    finally:
        app.quit();root.mainloop()
if __name__=='__main__':run(gui=True)
