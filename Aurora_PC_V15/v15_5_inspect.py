from v15_5_probe import ROOT,cv,np,json
from fusion import depth_roi
from pathlib import Path
from collections import Counter

def inspect(out):
    cal=json.loads((out/'session.json').read_text('utf8'))['calibration']
    for i in (1,45,90):
        z=np.load(out/f'depth_{i}.npy');g=cv.imdecode(np.fromfile(out/f'frame_{i}.png',np.uint8),0)
        valid=np.isfinite(z)&(z>0)
        print(i,'gray',np.percentile(g,[0,5,50,95,100]),'std',g.std().round(1),'z',np.percentile(z[valid],[1,25,50,75,95,99]).round(3),'fraction sub .06',((z<.06)&valid).mean().round(3))
        print('sample grid Z cm (0=missing)')
        print(np.array([[int(100*np.median(np.where(valid,z,0)[y-8:y+8,x-8:x+8])) for x in range(16,416,32)] for y in range(16,224,32)]))
        for line in cv.resize(g,(72,17),interpolation=cv.INTER_AREA):print(''.join(' .:;-+=*#%@'[int(a)*11//256] for a in line))
if __name__=='__main__':inspect(sorted((ROOT/'results'/'v15_5').glob('*_probe'))[-1])
