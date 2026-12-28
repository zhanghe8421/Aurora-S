"""Render V15.9 vs V15.10 using offline replay decisions, not a new recording."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_10.evaluate import OUT,SESSION,records,cv
from v15_9 import video

def main():
    folder=SESSION/'D04_b58308148ed8'
    m,original,frames,t,marks=video.load(folder)
    keys=['V15.9','V15.10'];m.update(build='PC 离线重放',scenario='30 → 40 cm 后移 · 第 2 次',state='同帧对照',algorithms={k:k for k in keys})
    video.COLORS.update({'V15.9':'#ffc481','V15.10':'#5ce9ac'})
    trial=[a for a in records.rows(OUT/'decisions.csv') if a['trial']==folder.name]
    rows=[{'frame':r['frame'],'phase':r['phase']} for r in original]
    for k in keys:
        lost=False;count=0;prev='';data=[r for r in trial if r['method']==k];assert len(data)==len(rows)
        for i,(row,r) in enumerate(zip(rows,data)):
            assert int(r['frame'])==i+1
            if r['state']!='LOCK':
                count+=int(lost and prev=='LOCK');lost=True
            prev=r['state']
            for f in ('state','reason','box'):row[k+'_'+f]=r[f]
            row[k+'_z_m']=r['z'];row[k+'_re_losses']=count
            if r['handover']=='1':row[k+'_reason']='局部接续 · 当前帧复核'
    marks[323]='新旧结果分歧';marks[333]='旧版恢复'
    renderer=video.Overlay(m,frames.shape[1:],len(frames),marks)
    def draw(i,im):return renderer.draw(im,rows[i],t[i])
    full=video.encode(OUT/'D04-2.mp4',(1280,720),round((len(t)-1)/t[-1],3),frames,draw)
    slow=video.encode(OUT/'D04-2_slow.mp4',(1280,720),round(full['fps']/4,3),frames[309:346],lambda i,im:draw(i+309,im))
    assert cv.imwrite(str(OUT/'frame323.jpg'),draw(322,frames[322]),[cv.IMWRITE_JPEG_QUALITY,96])
    print(full,slow)
if __name__=='__main__':main()
