"""Read once; replay identical Aurora frames in memory. Never save images."""
from fusion import *
from datetime import datetime
from collections import Counter
from importlib.util import spec_from_file_location,module_from_spec
import threading,json,csv

def run():
    src=spec_from_file_location('previous_C',HERE.parent/'Aurora_PC_V13C'/'fusion.py')
    c=module_from_spec(src);src.loader.exec_module(c)
    dest=HERE/'runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f_PAIRED');dest.mkdir(parents=True)
    stop=threading.Event();frames=[]
    def emit(k,v):
        if k=='aligned' and (not frames or frames[-1][0]<v[0]):
            frames.append(v)
            if len(frames)>=121:stop.set()
    timer=threading.Timer(26,stop.set);timer.start()
    try:device.capture('192.168.11.1',stop,emit)
    finally:timer.cancel()
    assert len(frames)==121,len(frames)
    ts,rgb,z,cal=frames[0];H,W=z.shape
    assert (W,H)==(416,224)
    gray=rgb if rgb.ndim==2 else cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    boxes=[(202,69,262,91),(318,53,364,89)]
    choices=[]
    for y in range(40,190,18):
        for x in range(60,370,28):
            b=(x-16,y-14,x+16,y+14);m=depth_roi(z,cal,b)
            if not m['valid']:continue
            tile=gray[y-14:y+14,x-16:x+16];contrast=tile.std()
            if contrast<8:continue
            choices.append((contrast+2*m['support']-.12*math.dist((x,y),(208,112)),b))
    if choices:boxes.append(max(choices)[1])
    report={'n_sensor':len(frames),'hz':120e9/(frames[-1][0]-ts),'rois':[], 'note':'Predefined coordinates from prior sessions are not known identities. Last optional ROI: first-frame texture and depth. No ground truth.'}
    with (dest/'compare.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        wr=csv.writer(fp);wr.writerow('roi,config,ts_ns,state,valid,reason,method,zone,x1,y1,x2,y2,z_m,process_ms'.split(','))
        for j,b in enumerate(boxes):
            row={'box':b};report['rois'].append(row)
            for key,model,cfg in [('C',c.Fusion(),c.Config()),('D_no_flow',Fusion(),Config(flow=False)),('D',Fusion(),Config())]:
                try:
                    try:model.select(model.step(frames[0],cfg),b)
                    except ValueError as e:row[key]=str(e);continue
                    states=Counter();reason=Counter();lat=[];valid=assist=0
                    for pair in frames[1:]:
                        a=model.step(pair,cfg);states[a.state]+=1;valid+=int(a.m['valid']);lat.append(a.ms)
                        if not a.m['valid']:reason[a.m['reason']]+=1
                        assist+=int(a.m.get('method')=='光流辅助')
                        wr.writerow([j,key,a.ts,a.state,int(a.m['valid']),a.m.get('reason'),a.m.get('method'),a.zone,*(a.box or ['']*4),a.m.get('z_m'),round(a.ms,3)])
                    row[key]=dict(states=states,valid=valid,assist=assist,reject=reason,p95_ms=round(float(np.percentile(lat,95)),3))
                finally:model.close()
    data=json.dumps(report,ensure_ascii=False,indent=2);(dest/'summary.json').write_text(data,encoding='utf-8');print(data)
if __name__=='__main__':run()
