import device,geometry,numpy as np,datetime,threading,csv,json,time
from collections import Counter
start=datetime.datetime.now().astimezone();out=device.ROOT/'runs'/(start.strftime('%Y%m%d_%H%M%S_%f')+'_TARGET_LIVE');out.mkdir();print(out)
s={'start':start.isoformat(),'reference_m':None,'address':'192.168.11.1','groups':[]};stop=threading.Event();rows=[];depth_ts=set();skip_until=0;warmup=0;last=None;depths=[]
def emit(k,v):
 global skip_until,warmup,last
 if k in ('device','calibration'):s[k]=v
 if k=='depth':depth_ts.add(v)
 if k!='aligned':return
 t,r,z,c=v
 if not warmup:warmup=t+1000000000
 if t<max(warmup,skip_until):return
 if rows:assert rows[-1]['ts_ns']<t
 fx,fy,cx,cy=geometry.validate(c,z.shape);u,w=round(cx),round(cy);m=geometry.measure(z,c,(u,w));group=len(rows)//30+1
 a=dict(group=group,index=len(rows)%30+1,ts_ns=t,**m);a.update(raw_z_m=float(z[w,u]) if np.isfinite(z[w,u]) else None,roi_gray=float(r[w-8:w+9,u-8:u+9].mean()),roi_change=float(np.abs(r[w-8:w+9,u-8:u+9].astype(float)-last).mean()) if last is not None else None);last=r[w-8:w+9,u-8:u+9].copy();rows.append(a);depths.append(z.copy())
 if len(rows)%30==0:
  ss=rows[-30:];x=[p['z_m'] for p in ss if p['valid']];summary={'group':group,'valid':len(x),'reasons':dict(Counter(p['reason'] for p in ss if not p['valid'])),'duration_s':(ss[-1]['ts_ns']-ss[0]['ts_ns'])/1e9}
  if x:summary.update(avg=float(np.mean(x)),median=float(np.median(x)),sd=float(np.std(x,ddof=1)) if len(x)>1 else None,limits=[min(x),max(x)])
  s['groups'].append(summary);print(summary);skip_until=t+1500000000
  if len(rows)==90:stop.set()
timer=threading.Timer(28,stop.set);timer.start()
try:device.capture(s['address'],stop,emit)
except Exception as e:s['error']=str(e);print(e)
finally:timer.cancel()
s.update(end=datetime.datetime.now().astimezone().isoformat(),records=len(rows),all_received_depth_count=len(depth_ts),all_samples_paired=all(r['ts_ns'] in depth_ts for r in rows));(out/'session.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),'utf8')
if rows:
 with (out/'points.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
 np.savez_compressed(out/'depth_only.npz',z=np.array(depths),ts_ns=[p['ts_ns'] for p in rows]);print(s['device'],len(rows),s['all_samples_paired'])
