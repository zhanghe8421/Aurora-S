from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'v15_6b'))
from recovery import Recovery,Options

def load_f02():
 p=ROOT/'runs/20261223_163329_066276_V155F_F02_1_40cm/fixed_roi.npz';a=np.load(p);meta=json.loads((p.parent/'F02.json').read_text('utf8'));ids=np.where((a['ts_ns']>=meta['start_ts'])&(a['ts_ns']<=meta['end_ts']))[0];return [(int(t),a['gray'][i],a['z_m'][i]) for t,i in zip(a['ts_ns'][ids],ids)]
def run(seq,box,opt):
 f=Recovery(opt);f.select(seq[0][0],seq[0][1],seq[0][2],box);return [f.update(ts,g,z) for ts,g,z in seq[1:]]
def main():
 opt=Options(multiscale=True,min_appearance_votes=3,min_depth_votes=3,confirmations=4,recovery_cooldown_s=.5)
 es=run(load_f02(),(0,0,24,22),opt);rest=[i for i,e in enumerate(es) if e.reason=='restored'];print('F02-B',len(es),{s:sum(e.state==s for e in es) for s in ('LOCK','SEARCH','CONFIRM','RESELECT')},rest[:10]);assert any(rest);assert all(e.depth_votes>=3 and e.confirmations>=4 for e in es if e.reason=='restored')
 gray=np.zeros((120,160),np.uint8);gray[45:67,65:89]=np.random.default_rng(4).integers(20,230,(22,24),dtype=np.uint8);z=np.ones_like(gray,dtype='float32')*.4;seq=[]
 for i in range(150):
  im=gray.copy();dep=z.copy()
  if 30<=i<75:im[45:67,65:89]=0;dep[45:67,65:89]=0
  seq.append((i*71428571,im,dep))
 e=run(seq,(65,45,89,67),opt);assert any(x.reason=='restored' for x in e);assert all(x.depth_votes>=3 and x.confirmations>=4 for x in e if x.reason=='restored');print('PASS strict 3/4 votes, 4 confirmations, cooldown')
if __name__=='__main__':main()
