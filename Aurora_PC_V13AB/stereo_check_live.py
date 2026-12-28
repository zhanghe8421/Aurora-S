"""Read-only live stereo consistency check. No frames are persisted."""
import device as dev, geometry, threading, numpy as np, cv2, json, csv, time, datetime, ctypes as C
from collections import Counter
class Cal(C.Structure): _fields_=[('lens',dev.U),('color',dev.U),('width',dev.I),('height',dev.I),('fps',dev.I),('intrinsics',dev.F*4),('distortion',dev.F*5)]
class Stereo(C.Structure): _fields_=[('mode',dev.U),('cal',Cal*4),('ext',(dev.F*16)*4)]
def run():
 root=dev.ROOT/'runs'/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_STEREO_LIVE');root.mkdir(parents=True);print(root)
 api=dev.bind();cam=Stereo();dll=C.CDLL(str(dev.ROOT/'slamtec_aurora_remote_sdk.dll'));get_cam=dll.slamtec_aurora_sdk_dataprovider_get_camera_calibration;get_cam.argtypes=[dev.P,C.POINTER(Stereo)];get_cam.restype=dev.I
 old=api['calib']
 def calib(s,p):
  r=old(s,p)
  if not r and get_cam(s,C.byref(cam))!=0:raise RuntimeError('camera calibration unavailable')
  return r
 api['calib']=calib;stop=threading.Event();cache={};pairs=[];data={};rows=[]
 def emit(k,v):
  if k in ('device','calibration'):data[k]=v
  if k=='preview':
   cache[v[0]]=v[1:]
   while len(cache)>24:cache.pop(next(iter(cache)))
  if k!='aligned':return
  t,r,z,c=v;valid=z[np.isfinite(z)&(z>0)];fx,fy,cx,cy=geometry.validate(c,z.shape);m=geometry.measure(z,c,(round(cx),round(cy)))
  rows.append([t,len(valid)/z.size,np.median(valid) if len(valid) else None,np.mean((z>0)&(z<.06)),m['valid'],m.get('z_m'),m['reason']]);
  if t in cache and (not pairs or t-pairs[-1][0]>=900000000):pairs.append((t,*cache[t],r,z))
  if len(pairs)>=12 or len(rows)>=235:stop.set()
 timer=threading.Timer(26,stop.set);timer.start()
 try:dev.capture('192.168.11.1',stop,emit,api=api)
 finally:timer.cancel()
 print('samples',len(pairs),len(rows));assert pairs and cam.mode==1
 with (root/'scene.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['ts_ns','positive_fraction','frame_positive_median','fraction_full_below_6cm','axis_valid','axis_z','axis_reason']);w.writerows(rows)
 data['camera']=[dict(intrinsics=list(a.intrinsics),distortion=list(a.distortion)[:4],lens=a.lens) for a in cam.cal[:2]];data['extrinsics']=list(cam.ext[0]);c=data['calibration'];E=np.array(cam.ext[0]).reshape(4,4);B=np.linalg.norm(E[:3,3]);R1=np.array(c['r1']).reshape(3,3);R2=R1@E[:3,:3].T;P=np.array(c['p1']).reshape(3,4)[:,:3];f=P[0,0];print('baseline',B,'T2',R2@E[:3,3]);assert np.allclose(R2@E[:3,3],[-B,0,0],atol=.0001)
 maps=[]
 for a,R in zip(cam.cal[:2],[R1,R2]):
  assert a.lens==2
  fx,fy,cx,cy=a.intrinsics;K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
  maps.append(cv2.fisheye.initUndistortRectifyMap(K,np.array(a.distortion[:4]),R,P,(c['width'],c['height']),cv2.CV_32FC1))
 data['axis_rejections']=dict(Counter(x[6] for x in rows if not x[4]));data['axis_valid']=sum(r[4] for r in rows);data['total']=len(rows);data['axis_z_median']=float(np.median([r[5] for r in rows if r[4]])) if data['axis_valid'] else None;data['mean_sub_6cm_fraction']=np.mean([r[3] for r in rows]);print({k:v for k,v in data.items() if k not in ('camera','extrinsics','calibration')});summaries=[];points=[]
 for t,left,right,rect,z in pairs:
  grey=lambda a:cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
  l,r=[cv2.remap(grey(im),*m,cv2.INTER_LINEAR) for im,m in zip([left,right],maps)];corr=np.corrcoef(l.ravel(),grey(rect).ravel())[0,1];mask=np.zeros_like(l);mask[15:-15,25:-25]=255;src=cv2.goodFeaturesToTrack(l,300,.018,8,mask=mask,blockSize=5)
  if src is None:continue
  kw=dict(winSize=(17,17),maxLevel=2);dst,a,e=cv2.calcOpticalFlowPyrLK(l,r,src,None,**kw);rev,b,_=cv2.calcOpticalFlowPyrLK(r,l,dst,None,**kw);d=src-dst
  good=(a[:,0]>0)&(b[:,0]>0)&(e[:,0]<14)&(np.linalg.norm(rev-src,axis=2)[:,0]<.65)&(abs(d[:,0,1])<.75)&(d[:,0,0]>.8)&(dst[:,0,0]>10)
  out=[]
  for (u,v),disp in zip(src[good,0],d[good,0,0]):
   m=geometry.measure(z,c,(round(float(u)),round(float(v))))
   if not m['valid']:continue
   out.append([float(disp),float(f*B/disp),m['z_m'],float(abs(disp-f*B/m['z_m']))]);points.append([t,float(u),float(v),*out[-1]])
  q=dict(ts=t,rect_corr=round(float(corr),4),corners=len(src),lk_matches=int(good.sum()),compared=len(out));
  if out:q.update(zip(['d_lk_px','z_lk_m','z_sdk_m','abs_d_diff_px'],np.median(out,axis=0).tolist()))
  summaries.append(q);print(q)
 data['checks']=summaries
 with (root/'matches.csv').open('w',encoding='utf-8-sig',newline='') as f1:
  w=csv.writer(f1);w.writerow(['ts_ns','u','v','d_lk_px','z_lk_m','z_sdk_m','abs_d_diff_px']);w.writerows(points)
 if points:data['compared']=len(points);data['median_abs_disparity_difference_px']=np.median([p[-1] for p in points]);data['within_1px']=sum(p[-1]<=1 for p in points);print('compared',len(points),data['median_abs_disparity_difference_px'],data['within_1px'])
 (root/'diagnostic.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),'utf8')
if __name__=='__main__':run()
