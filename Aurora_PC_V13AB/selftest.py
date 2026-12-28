"""No camera, device connection, firmware operations or network access required."""
import unittest, time, tempfile, csv, json, threading, math, hashlib
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import app,device as d
from geometry import measure,compare,to_pixel
P={'width':31,'height':21,'p1':[10,0,15,0,0,10,10,0,0,0,1,0]}
Z=np.full((21,31),2.,np.float32)

class Range(unittest.TestCase):
    def test_optical_axis(self):
        a=measure(Z,P,(15,10));self.assertEqual([a[k] for k in ('x_m','y_m','range_m','az_deg','el_deg')],[0,0,2,0,0])
    def test_off_axis(self):
        a=measure(Z,P,(25,0));self.assertEqual(a['az_deg'],45);self.assertAlmostEqual(a['el_deg'],35.26438968);self.assertAlmostEqual(a['range_m'],math.sqrt(12));self.assertEqual(a['z_m'],2)
        b=measure(Z,P,(5,20));self.assertLess(b['az_deg'],0);self.assertLess(b['el_deg'],0)
    def test_demo_cal(self):
        cal=json.loads((d.ROOT/'demo_calibration.json').read_text())['depth_calib']; z=np.ones((224,416));a=measure(z,cal,(208,112));self.assertTrue(a['az_deg']<0 and a['el_deg']<-20)
    def test_reference(self):
        self.assertEqual(compare(measure(Z,P,(15,10)),'1.5')['error_z_m'],.5)
        for r in ['nan','0','-1','xx','inf']:
            with self.assertRaises(ValueError):compare({},r)
    def test_invalid_center(self):
        for v in (np.nan,np.inf,-np.inf,0,-1,9):
            z=Z.copy();z[10,15]=v;self.assertFalse(measure(z,P,(15,10))['valid'])
    def test_sparse_edge(self):
        z=Z.copy();z[:,16:]=5;self.assertFalse(measure(z,P,(15,10))['valid'])
        z[:]=0;z[10,15]=2;self.assertFalse(measure(z,P,(15,10))['valid']);self.assertTrue(measure(Z,P,(0,0))['valid']);self.assertFalse(measure(Z,P,(-1,0))['valid'])
    def test_projection(self):
        for p in [dict(P,width=1),dict(P,p1=[0]*12)]:
            with self.assertRaises(ValueError):measure(Z,p,(15,10))
    def test_letterbox(self):
        f=lambda x,y:to_pixel(x,y,(10,20,62,42),Z.shape)
        self.assertEqual(f(71,61),(30,20));self.assertEqual(f(40,40),(15,10));self.assertIsNone(f(72,62));self.assertIsNone(f(9,31))
    def test_invalid_heat(self):
        a=app.heat(np.array([[np.inf,np.nan,-np.inf,0,1]],np.float32));self.assertTrue((a[0,:4]==0).all());self.assertTrue(a[0,4].any())

class Transport(unittest.TestCase):
    def test_dll(self):
        lib=d.ROOT/'slamtec_aurora_remote_sdk.dll'; self.assertEqual(hashlib.sha256(lib.read_bytes()).hexdigest(),'203c8bf4246ba832772fa97be5628dad2d48b1d70ab92dd45560843cfb30e8e7')
        self.assertEqual(len(d.bind()),10)
    def test_stride(self):
        b=d.C.create_string_buffer(bytes([3,2,1,0,6,5,4,0]),8);a=d.unpack(d.Desc(1,2,4,1,8),b);b[0]=9;self.assertEqual(a.tolist(),[[[1,2,3]],[[4,5,6]]]);
        with self.assertRaises(ValueError):d.unpack(d.Desc(2,2,4,1,8),b)
    def test_pair(self):
        with self.assertRaises(ValueError):d.matched(1,2,Z,Z,P)
        with self.assertRaises(ValueError):d.matched(2,2,Z,Z[:1],P)
        self.assertEqual(d.matched(3,3,Z,Z,P)[0],3)
    def test_fault_cleanup(self):
        log=[];a=dict(create=lambda *args:1,connect=lambda *args:-1,release=lambda h:log.append('free'))
        with self.assertRaises(RuntimeError):d.capture('192.168.11.1',threading.Event(),lambda *x:None,a)
        self.assertEqual(log,['free'])
    def test_mock_sdk(self):
        log=[];stop=threading.Event();feed=app.Feed();count=[0]
        def calib(h,c):
            c._obj.width=31;c._obj.height=21;c._obj.p1[:]=P['p1'];return 0
        def preview(h,t,p,pb,n):
            p._obj.ts=109;p._obj.stereo=1;p._obj.left=p._obj.right=d.Desc(1,1,3,1,3);return 0
        def depth(h,t,f,b):
            f._obj.ts=100;f._obj.desc=d.Desc(31,21,31*4,3,Z.nbytes);d.C.memmove(b._obj.ptr,Z.ctypes.data,Z.nbytes);return 0
        def rect(h,t,f,b):
            count[0]+=1;f._obj.ts=98+count[0]; f._obj.desc=d.Desc(31,21,93,1,1953);return 0
        def emit(k,x):
            feed.emit(k,x)
            if k=='aligned':stop.set()
        a=dict(create=lambda *args:1,connect=lambda *args:0,release=lambda h:log.append('free'),disconnect=lambda h:log.append('close'),info=lambda *args:-7,subscribe=lambda *args:0,calib=calib,preview=preview,depth=depth,rect=rect)
        d.capture('192.168.11.1',stop,emit,a);s,n,_=feed.read();self.assertEqual(n,{'preview':1,'depth':1,'aligned':1});self.assertEqual(s['aligned'][1][0],100);self.assertEqual(count[0],2);self.assertEqual(log,['close','free']);np.testing.assert_array_equal(s['aligned'][1][2],Z)
    def test_stale_and_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=app.tk.Tk();root.attributes('-alpha',0);ui=app.App(root,True,Path(tmp));root.update()
            try:
                ui.connect();limit=time.monotonic()+4
                while not ui.packet and time.monotonic()<limit:root.update();time.sleep(.01)
                self.assertIsNotNone(ui.packet);ui.chosen=(290,110);ui.show_result();ui.reference.insert(0,'2');ui.start_batch();limit=time.monotonic()+6
                while ui.batch is not None and time.monotonic()<limit:root.update();time.sleep(.008)
                self.assertIsNone(ui.batch);self.assertIn('30/30',(ui.session/'采样摘要.txt').read_text('utf-8-sig'))
                with (ui.session/'points.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
                self.assertEqual(len(set(row['ts_ns'] for row in r)),30);self.assertTrue(all(float(row['error_z_m'])==0 for row in r))
                ui.feed.stop.set();ui.worker.join();ui.worker=SimpleNamespace(is_alive=lambda:True,join=lambda x:None);ui.feed.stop.clear();time.sleep(.86);root.update();self.assertIsNone(ui.packet);self.assertIsNone(ui.ruler);self.assertEqual(len(ui.pic),0)
            finally:ui.quit()
    def test_demo_ui(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=app.tk.Tk();root.attributes('-alpha',0);fail=[];root.report_callback_exception=lambda *exc:fail.append(exc)
            ui=app.App(root,True,Path(tmp));root.geometry('1100x690');root.update();ui.connect()
            def pump(sec):
                end=time.monotonic()+sec
                while time.monotonic()<end:root.update();time.sleep(.009)
            try:
                pump(.9);self.assertEqual(len(ui.pic),4);self.assertGreater(ui.feed.read()[1]['aligned'],5)
                ui.freeze();ts=ui.packet[0];pump(.16);self.assertEqual(ui.packet[0],ts)
                def click(i,u,v):
                    x,y,w,h=ui.bounds[i];ui.can[i].event_generate('<Button-1>',x=x+int((u+.5)*w/416),y=y+int((v+.5)*h/224));root.update()
                click(2,290,119);self.assertEqual(ui.ruler['z_m'],2);ui.reference.insert(0,'1.95');ui.save();click(3,10,18);self.assertFalse(ui.ruler['valid']);ui.save();ui.freeze();pump(.2);self.assertGreater(ui.packet[0],ts)
                ui.connect();pump(.3);self.assertIsNone(ui.packet);self.assertIsNone(ui.ruler);self.assertIsNone(ui.worker)
                with (ui.session/'points.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
                self.assertEqual(len(r),2);self.assertEqual(r[0]['mode'],'SIM');self.assertAlmostEqual(float(r[0]['error_z_m']),.05);self.assertEqual(r[1]['range_m'],'');self.assertEqual(json.loads((ui.session/'session.json').read_text('utf8'))['points'],2)
                ui.connect();pump(.3);self.assertIsNotNone(ui.packet);self.assertFalse(fail)
            finally:ui.quit()

if __name__=='__main__':unittest.main(verbosity=2)

