"""Deliver V15.5-B evidence with source time and frame indices. No live device required."""
from v15_5b_review import BASE,load,csv,np,sys
import cv2 as cv

def run(name):
    out=BASE/name; m=load(out/'protocol.json'); s=load(out/'audit.json')
    with (out/'frames.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
    with (out/'control.csv').open(encoding='utf-8-sig') as f:ctrl=list(csv.DictReader(f))
    assert len(r)-1==len(ctrl)==s['n'] and all(a['ts_ns']==b['ts_ns'] for a,b in zip(r[1:],ctrl))
    im=np.memmap(out/'rgb.u8',mode='r',dtype=np.uint8,shape=(len(r),*m['rgb_shape']))
    z=np.memmap(out/'z.f32',mode='r',dtype=np.float32,shape=(len(r),*m['z_shape']))
    assert s['n']>=270
    video=out/'A2_30cm.mp4'; w=cv.VideoWriter(str(video),cv.VideoWriter_fourcc(*'mp4v'),14,(1248,456))
    if not w.isOpened():raise IOError('Cannot start encoder')
    try:
        for j,seg in enumerate(s['segments'],1):
            for i in range(int(seg['first'])-1,int(seg['last'])):
                row=r[i]; vs=z[i];block=im[i][:,:,::-1].copy();color=np.zeros_like(block)
                for lo,hi,bgr in [(0,.24,(152,82,136)),(.24,.36,(147,184,22)),(.36,.50,(67,161,230)),(.50,np.inf,(158,118,70))]:color[(vs>=lo)&(vs<hi)&(vs>0)]=bgr
                frame=np.full((456,1248,3),(43,31,18),np.uint8);frame[50:386]=cv.resize(np.hstack((block,color)),(1248,336))
                def label(x,y,t,c=(246,246,246),size=.62):cv.putText(frame,t,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,c,1,cv.LINE_AA)
                label(14,33,f"AURORA S    {j}/3    source #{i+1}    t={float(row['sec']):.2f} s")
                label(645,33,'Z (cm)',size=.62)
                for x,t,co in zip([752,868,984,1100],['<24','24-36','36-50','>=50'],[(152,82,136),(147,184,22),(67,161,230),(158,118,70)]):
                    cv.rectangle(frame,(x,15),(x+21,35),co,-1);label(x+28,33,t,size=.62)
                import json
                box=json.loads(row['box'])
                if box:
                    x,y,u,v=box
                    for delta in [0,624]:
                        cv.rectangle(frame,(delta+round(x*1.5),50+round(y*1.5)),(delta+round(u*1.5),50+round(v*1.5)),(110,255,120),2)
                        cv.drawMarker(frame,(delta+round((x+u)*.75),50+round((y+v)*.75)),(255,255,255),cv.MARKER_CROSS,14,2)
                def val(t):return f'{1000*float(t):.2f} mm' if t else '--'
                label(14,428,f"{row['state']}  /  {row['zone']}     Z: {val(row['track'])}    R: {val(row['range_m'])}",(141,255,162))
                label(645,428,f"V15.5 replay   (0.25-3.00 m)    Z: {val(ctrl[i-1]['z_m'])}",(93,211,255))
                w.write(frame)
    finally:w.release()
    cap=cv.VideoCapture(str(video));count=0
    while True:
        ok,b=cap.read()
        if not ok:break
        assert b.shape[:2]==(456,1248);count+=1
    cap.release();assert count==270;print(video,count)

if __name__=='__main__':run(sys.argv[1])

