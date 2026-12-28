"""Cache unannotated detector outputs once for every variant, never input GT to the tracker."""
from fusion import Fusion, engine, HERE, cv, np
import json,sys,hashlib

from contrast import detector_image

def build(offset,mode='raw'):
    out=HERE/'cache';out.mkdir(exist_ok=True)
    transform=mode.removeprefix('next_')
    f=Fusion(25)
    try:
        for key,(seq,start) in engine.SEQUENCES.items():
            stem=out/f'{seq}_{start+offset}_{mode}'
            f.reset();frames=[];rows=[]
            for i in range(offset,offset+200):
                bgr=cv.resize(engine.fish_frame(key,i),(416,224),interpolation=cv.INTER_AREA)
                g=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)
                frames.append(g);rows.append(f.detect(bgr if transform=='color' else detector_image(cv.cvtColor(g,cv.COLOR_GRAY2BGR),transform)))
            meta=dict(mode=mode,seq=seq,first=start+offset,device=str(f.yolo.device),fps=25,
                      weight_sha256=hashlib.sha256((engine.ROOT/'sim/weights/mft25_3ep_best.pt').read_bytes()).hexdigest())
            np.savez_compressed(str(stem)+'.npz',frames=np.stack(frames),tracks=json.dumps(rows),meta=json.dumps(meta))
            print(meta,sum(map(len,rows)),flush=True)
    finally:f.close()
if __name__=='__main__':
    for mode in (sys.argv[1] if len(sys.argv)>1 else 'raw,clahe,color').split(','):
        build(200 if mode.startswith('next_') else 0,mode)
