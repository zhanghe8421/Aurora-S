"""Transcode the two full-rate offline test recordings for easy playback."""
import json, subprocess
from pathlib import Path
import cv2
base = Path(__file__).resolve().parent
ff = next((base.parent.parent/'work'/'rtsp_tools').rglob('ffmpeg-*.exe'))
data = json.loads((base/'tests/profile.json').read_text(encoding='utf8'))
for key, label in [('par1','鱼群'),('tank_1','水箱')]:
    src = base/'tests/runs'/data[key]['folder']/'tracked.mp4'
    out = base/(label + '追踪示例.mp4')
    subprocess.run([str(ff),'-loglevel','error','-y','-i',str(src),'-an','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
    c = cv2.VideoCapture(str(out))
    n = 0
    while True:
        ok, frame = c.read()
        if not ok: break
        n += 1
    print(out.name,n,c.get(cv2.CAP_PROP_FPS),out.stat().st_size)
    c.release()
    assert n == 200
