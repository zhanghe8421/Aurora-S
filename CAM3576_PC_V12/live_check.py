from engine import HERE, Engine,TANK,cv, FISH, DEMO, np
from pipeline import LiveSource
import time,subprocess,json, socket, csv
from unittest.mock import patch

def mock_usb():
    class Device:
        def __init__(self):self.n=0
        def isOpened(self):return True
        def get(self,k):return 30
        def read(self):
            time.sleep(.01);self.n+=1
            return (True,np.zeros((48,64,3),np.uint8)) if self.n<12 else (False,None)
        def release(self):pass
    with patch.object(LiveSource,'_open',lambda *a:Device()):
        src=LiveSource('0')
        try:
            time.sleep(.06);first=src.latest();assert first[3]>0
            while src.latest()[2]==first[2]:pass
        finally:src.release()
        assert not src.thread.is_alive()
    try:LiveSource('999')
    except OSError:return True
    raise AssertionError('invalid camera accepted')

def run(gui=False):
    report={} if gui else {'usb_mock_and_invalid_device':mock_usb()}
    tools=HERE.parents[1]/'work'/'rtsp_tools'
    ff=next(tools.rglob('ffmpeg-*.exe'))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    addr=f'127.0.0.1:{port}'
    url='rtsp://'+addr+'/fish'
    conf=tools/'loopback.yml'
    conf.write_text(f"""rtspAddress: {addr}
rtspTransports: [tcp]
rtmp: false
hls: false
webrtc: false
srt: false
moq: false
paths:
  fish:
""",encoding='ascii')
    jobs=[]
    def start(*args):
        j=subprocess.Popen(args,creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
        jobs.append(j);return j
    def publish():
        return start(ff,'-loglevel','error','-re','-stream_loop','-1','-framerate','25','-start_number','1502','-i',str(DEMO/'BT-001__%06d.jpg'),'-an','-c:v','libx264','-threads','3','-preset','ultrafast','-tune','zerolatency','-pix_fmt','yuv420p','-g','15','-f','rtsp','-rtsp_transport','tcp',url)
    s=Engine(HERE/'tests'/'rtsp')
    try:
        server=start(tools/'mtx'/'mediamtx.exe',conf);time.sleep(.5);assert server.poll() is None
        pub=publish();time.sleep(.9);assert pub.poll() is None
        if gui:
            from live_ui_check import exercise
            return exercise(url,pub,publish)
        s.enh=True;s.load(url,'fish');assert s.live and (s.w,s.h)==(1920,1080)
        for _ in range(10):assert s.next_frame()
        s.record();a=s.drops;t=time.perf_counter()
        for _ in range(120):assert s.next_frame()
        report.update(fps=round(120/(time.perf_counter()-t),2),dropped=s.drops-a,frames=120,nominal=s.fps)
        g=s.generation
        assert s.rows
        s.selected=s.rows[0][4]
        pub.terminate();pub.wait();time.sleep(.18);pub2=publish();print(report,flush=True)
        for _ in range(100):
            s.next_frame()
            if s.generation!=g:break
        assert s.generation>g and s.selected is None
        s.finish();d=s.last_saved
        assert url not in (d/'summary.json').read_text()
        with (d/'frames.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        assert len(rows)>=122 and all(float(b['time_s'])>float(a['time_s']) for a,b in zip(rows,rows[1:]))
        decoder=cv.VideoCapture(str(d/'tracked.mp4')); count=0
        while decoder.read()[0]:count+=1
        decoder.release();assert count==len(rows)
        report.update(decoded=count)
        cap=s.cap;s.close();assert not cap.thread.is_alive()
        report.update(reconnected=True,clean_close=True,folder=d.name)
        print(report);(HERE/'tests'/'live.json').write_text(json.dumps(report,indent=2))
    finally:
        s.close()
        for j in jobs[::-1]:
            if j.poll() is None:j.terminate();j.wait()
if __name__=='__main__':run()
