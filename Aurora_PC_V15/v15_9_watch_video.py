"""Compatibility sidecar for a V15.9-D.1 UI already in use. No camera connection."""
import time,sys
from v15_9.video_session import ROOT,SessionVideos,read

def attach():
    now=time.time(); candidates=[]
    for p in (ROOT/'runs').glob('*_V159_LIVE/guide_status.json'):
        if now-p.stat().st_mtime<10 and not (p.parent/'video_status.json').exists():candidates.append(p)
    if len(candidates)!=1:raise RuntimeError('需要唯一正在运行且未接入录像的 V15.9 实物会话')
    status=candidates[0];videos=SessionVideos(status.parent);print('Attached:',status.parent,flush=True)
    while True:
        videos.scan()
        if time.time()-status.stat().st_mtime>30:
            videos.scan();break
        time.sleep(.75)

if __name__=='__main__':attach()
