from pathlib import Path
import numpy as np,cv2 as cv,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v15_6'))
from recovery import Recovery
base=Path(__file__).resolve().parents[1]/'runs'
for f in [base/'20261223_163329_066276_V155F_F02_1_40cm'/'fixed_roi.npz',*sorted(next(base.glob('*F06_LIVE')).glob('occlusion_*/raw.npz'))]:
 a=np.load(f);c=Recovery();i=8 if 'gray' in a else 0;im=a['gray'][i] if i else cv.cvtColor(a['rgb'][i],cv.COLOR_RGB2GRAY);box=(0,0,24,22) if i else json.loads((f.parent/'plan.json').read_text('utf8'))['roi']
 try: print(f.parent.name,[(p.x,p.y,p.image.shape,round(p.initial_z,3)) for p in c.select(a['ts_ns'][i],im,a['z_m'][i],box)])
 except ValueError as exc:print(exc)
