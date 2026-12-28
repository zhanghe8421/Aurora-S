import json, csv, time, traceback
from PIL import ImageGrab
from studio import Studio,tk,HERE,TANK,FISH,cv
from unittest.mock import patch

root=tk.Tk();root.geometry("+8+30");root.attributes("-topmost",True)
app=Studio(root,TANK,HERE/'tests'/'ui')
errors=[]
def error(*args):errors.append(''.join(traceback.format_exception(*args)))
root.report_callback_exception=error
report={}
def wait(until=lambda:True,timeout=75):
    deadline=time.monotonic()+timeout
    while True:
        root.update()
        if errors:raise RuntimeError(errors)
        if not app.queue and not app.job and until():return
        if time.monotonic()>deadline:raise TimeoutError((app.note['text'],app.cmd,app.s.n))
        time.sleep(.002)

def mouse(event,x,y):
    l,t,w,h,W,H=app.mapping
    app.canvas.event_generate(event,x=l+round(x*w/W),y=t+round(y*h/H))

def capture(name):
    root.update()
    x,y=root.winfo_rootx(),root.winfo_rooty()
    ImageGrab.grab((x,y,x+root.winfo_width(),y+root.winfo_height())).save(HERE/'tests'/(name+'.png'))

def playback(n):
    begin=time.perf_counter()
    app.play_btn.invoke()
    while app.s.n<n or app.job:
        root.update()
        if errors:raise RuntimeError(errors)
        if app.s.n>=n and app.playing:app.play_btn.invoke()
        if time.perf_counter()-begin>50:raise TimeoutError(app.note['text'])
        time.sleep(.001)
    wait()
    return time.perf_counter()-begin

try:
    wait();s=app.s
    assert app.view and s.state=='LOCK',app.note['text']
    assert app.point(-5,-5) is None
    capture('tank_ui')
    app.clear_btn.invoke();wait();assert s.state=='READY'
    root.geometry('1120x710');root.update()
    mouse('<Button-1>',762,592);mouse('<B1-Motion>',622,500);mouse('<ButtonRelease-1>',622,500);wait()
    assert s.state=='LOCK' and abs(s.center[0]-692)<=2 and abs(s.center[1]-546)<=2,(app.note['text'],s.center)
    report['roi_center']=s.center
    app.sliders[0].set(20);app.sliders[1].set(75);wait()
    assert s.bounds==(20,75) and s.zone=='WEAK',(s.bounds,s.zone)
    app.rec_btn.invoke();wait();assert s.rec
    before=s.preview.copy();raw=s.raw.copy()
    app.check.invoke();wait();assert s.enh and (before!=s.preview).any() and (s.raw==raw).all()
    assert s.display_mode=='V6' and s.student.iteration==1200
    app.algorithm.invoke();wait();assert s.display_mode=='BG+'
    app.algorithm.invoke();wait();assert s.display_mode=='V6'
    app.step_btn.invoke();wait();assert s.n==2
    app.snap_btn.invoke();wait();assert s.last_saved.is_file()
    app.check.invoke();wait();assert not s.enh
    dt=playback(62);report['tank_preview_record_60_seconds']=round(dt,3)
    app.rec_btn.invoke();wait();assert not s.rec
    out=s.last_saved
    cap=cv.VideoCapture(str(out/'tracked.mp4'));n=0
    while cap.read()[0]:n+=1
    cap.release()
    with (out/'frames.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    assert n==len(rows)==62 and rows[1]['enhanced']=='1' and rows[2]['enhanced']=='0' and rows[1]['zone']=='WEAK'
    report['decoded_frames']=n
    app.restart.invoke();wait();assert s.n==1 and s.state=='LOCK'
    with patch('studio.filedialog.askopenfilename',return_value=str(out/'tracked.mp4')):
        app.open_file();wait();assert s.source==str(out/'tracked.mp4') and s.state=='READY'
    app.load(FISH,'fish');wait();assert app.view,app.note['text']
    mouse('<Button-1>',1215,775);mouse('<ButtonRelease-1>',1215,775);wait()
    assert s.state=='LOCK',app.note['text']
    report['fish_id']=s.selected
    capture('fish_ui')
    report['fish_preview_30_seconds']=round(playback(31),3)
    target=s.selected
    app.check.invoke();wait();assert s.enh and s.selected==target
    assert not s.detect_v6 and s.display_mode=='V6'
    app.perf_btn.invoke();wait();app.open_rtsp.invoke();assert '请输入' in app.hint['text']
    app.interval.set(2);app.par.set(False);app.gpu.set(False);app.apply_btn.invoke();wait()
    assert not s.options.parallel and s.options.interval==2 and not s.options.gpu_rebuild
    app.perf_btn.invoke();wait();app.interval.set(1);app.par.set(True);app.gpu.set(True);capture('performance_ui')
    app.apply_btn.invoke();wait();assert s.options.parallel and s.options.interval==1 and s.options.gpu_rebuild
    report['tune']=True
    app.rec_btn.invoke();wait();start=s.n;rec=s.rec.path
    dt=playback(111)
    report['gui_record']={'frames':s.n-start,'elapsed':dt,'fps':round((s.n-start)/dt,2)}
    app.rec_btn.invoke();wait();assert json.loads((rec/'summary.json').read_text())['frames']==1+s.n-start
    app.detcheck.invoke();wait();assert s.detect_v6 and s.n==1 and s.selected is None
    mouse('<Button-1>',1215,775);mouse('<ButtonRelease-1>',1215,775);wait()
    assert s.state=='LOCK',app.note['text']
    capture('v6_ui')
    report['v6_input_replay']=True
    app.rec_btn.invoke();wait();folder=s.rec.path
    app.step_btn.invoke();wait()
    print(report,flush=True)
finally:
    app.quit();root.mainloop()
assert json.loads((folder/'summary.json').read_text())['frames']==2
report['close_flush']=True
assert all(r['enhanced']=='1' and r['display_mode']=='V6' and r['detector_input']=='V6' for r in csv.DictReader((folder/'frames.csv').open(encoding='utf-8-sig')))
report['enhanced_fish_record']=True
(HERE/'tests'/'gui.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


