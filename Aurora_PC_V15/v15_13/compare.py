"""Render only decisions from actual E09 replay. No test image fed into selection."""
from pathlib import Path
import sys,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_13.evaluate import ROOT,OUT,records,OLD,NEW,Texture,cv,np,read
from v15_12 import videos as source
from v15_9 import video
from PIL import Image,ImageDraw


def main():
    s=next(i for i in records.rows(OUT/'sources.csv') if i['key']=='E09');path=ROOT/s['path']
    m,live,im,t,marks=source.load(path);seed=np.load(path/'selection.npz');g=cv.cvtColor(seed['bgr'],cv.COLOR_BGR2GRAY)
    obj=Texture();obj.select(int(seed['ts_ns']),g,seed['z_m'],m['roi']);x,y,r,b=obj.roi
    crop=Image.fromarray(g[y-5:b+5,x-5:r+5]).convert('RGB').resize((400,400),Image.Resampling.NEAREST)
    pic=Image.new('RGB',(896,563),'#0d1e2e');d=ImageDraw.Draw(pic)
    for i,(name,caption) in enumerate([(OLD+'   /   固定分区','2 个有效区，少于 3 个'),(NEW+'   /   自适应分区','3 个独立区域，支持深度复核')]):
        left=30+i*436;pic.paste(crop,(left,66));col='#ffcd82' if i==0 else '#69ebba'
        d.text((left,16),name,font=video.font(24),fill=col)
        blocks=[(u,v,g[y+v:y+v+15,x+u:x+u+15]) for v in (5,20) for u in (5,20)] if i==0 else obj.panels[1.]
        for u,v,patch in blocks:
            a=left+40+u*8;c=106+v*8;side=len(patch)*8
            d.rectangle((a,c,a+side-1,c+side-1),outline=col if patch.std()>=6 else '#ff6868',width=3)
            d.text((a+4,c+side-25),f'{patch.std():.1f}',font=video.font(15),fill='white',stroke_width=2,stroke_fill='black')
        d.text((left,475),caption,font=video.font(20),fill=col)
    d.text((30,519),'E09 实物初选帧放大 · 数字为灰度标准差 · 红色表示纹理不足',fill='#b5d2e4',font=video.font(18));pic.save(OUT/'layout.png')
    data=records.rows(OUT/'frames.csv');rows=[dict(frame=r['frame'],phase=r['phase']) for r in live]
    for k in [OLD,NEW]:
        detail=[a for a in data if a['case']=='E09' and a['method']==k];assert len(detail)==len(rows)
        for i,(line,a) in enumerate(zip(rows,detail)):
            assert a['frame']==line['frame'] and a['ts_ns']==live[i]['ts_ns']
            for key in ('state','reason','box'):line[k+'_'+key]=a[key]
            line[k+'_z_m']=a['depth'];line[k+'_re_losses']=0
    video.COLORS.update({OLD:'#ffcd82',NEW:'#6bedbb'});m.update(algorithms={k:k for k in (OLD,NEW)},state='离线重放',build='同一输入',scenario='其他实物 · 遮挡后返回')
    marks[103]='V15.13 恢复';renderer=video.Overlay(m,im.shape[1:],len(rows),marks)
    def draw(j,frame):
        # Reuse the version-neutral base overlay (no V15.12-specific dashboard).
        return renderer.draw(frame,rows[j],t[j])
    fps=round((len(rows)-1)/t[-1],3)
    info=video.encode(OUT/'E09.mp4',(1280,720),fps,im,draw)
    slow=video.encode(OUT/'E09_slow.mp4',(1280,720),round(fps/4,3),im[88:130],lambda i,frame:draw(i+88,frame))
    assert cv.imwrite(str(OUT/'restored.jpg'),draw(102,im[102]),[cv.IMWRITE_JPEG_QUALITY,96]);print('PASS',info,slow)
if __name__=='__main__':main()
