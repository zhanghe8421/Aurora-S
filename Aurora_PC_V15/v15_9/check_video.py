from pathlib import Path
import sys,tempfile,json,shutil
from unittest.mock import patch
import cv2 as cv
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_9 import check_bench
from v15_9_video_console import VideoWorkbench
from v15_9.video import ROOT,read,load,export
from v15_9.video_session import SessionVideos

with patch.object(check_bench,'Workbench',VideoWorkbench),patch.object(check_bench.device,'capture',side_effect=AssertionError('live forbidden')) as camera:
    result=check_bench.gui();camera.assert_not_called()
folder=(ROOT/result['trial']).parent
sessions=SessionVideos(folder);sessions.scan();assert len(sessions.finished)==3, sessions.status
for p,info in sessions.finished.items():
    print(p.name,info['reason'],info['raw'],info['review'])
    meta,rows,frames,times,marks=load(p)
    assert info['raw']['frames']==info['review']['frames']==len(rows)
    assert info['raw']['codec']==info['review']['codec']=='H264'
    cap=cv.VideoCapture(str(p/'video/original.mp4'))
    for frame in frames:
        ok,im=cap.read();assert ok and np.abs(im.astype(float)-frame).mean()<10
    cap.release()
    if meta['state']=='COMPLETE':
        assert len(marks)==3
        with tempfile.TemporaryDirectory() as tmp:
            q=Path(tmp)/p.name;q.mkdir()
            for file in ('layout.json','frames.csv','trial.json','ts.i64'):shutil.copyfile(p/file,q/file)
            (q/'frames.bgr').write_bytes(b'broken')
            try:export(q)
            except ValueError:pass
            else:raise AssertionError('truncated archive accepted')
            assert not (q/'video').exists()
assert {i['reason'] for i in sessions.finished.values()}=={'COMPLETE','USER_ABORT','STREAM_LOST'}
print('PASS',folder)
