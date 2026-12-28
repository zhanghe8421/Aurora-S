"""Read-only replay of the archived frames and decisions; no SDK or tracker calls."""
import ast, csv, hashlib, json, os, shutil, tempfile
from pathlib import Path
from html import escape
from functools import lru_cache
import cv2 as cv
import numpy as np
from PIL import Image, ImageFont, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
COLORS={'C':'#75c7ff','V15.7':'#ffd178','V15.8':'#e3abff','V15.9':'#5ce9ac','V15.9L':'#ffb36c'}
STATES={'LOCK':'锁定','SEARCH':'搜索','CONFIRM':'确认中','VERIFY':'位移复核','RESELECT':'需重选'}
PHASE={'BASELINE':'准备','ACTION':'遮挡提示','WAIT':'等待标记','PENDING':'等待确认','OBSERVE':'确认后观察'}
EVENTS={'COVER_CUE':'遮挡提示','UNCOVER_CUE':'撤板提示','A_FAR_40':'确认 A 后移','B_NEAR':'确认 B 在近处','B_SAME_RANGE':'确认 B 在原位'}

@lru_cache(None)
def font(size):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def load(path):
    meta=read(path/'trial.json');h,w,c=read(path/'layout.json')['bgr_shape']
    ts=np.fromfile(path/'ts.i64',dtype='<i8');n=len(ts)
    with (path/'frames.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if not (n and n==len(rows)==meta['persisted']==meta['frames'] and c==3 and w%2==h%2==0
            and (path/'ts.i64').stat().st_size==8*n and (path/'frames.bgr').stat().st_size==n*h*w*c
            and np.all(np.diff(ts)>0) and meta['state'] in ('COMPLETE','REVIEW')):
        raise ValueError('原始帧、时间戳或日志不完整，不生成可能错位的回放')
    for j,r in enumerate(rows):
        if not (r['trial_id']==meta['trial_id']==path.name and int(r['frame'])==j+1 and int(r['ts_ns'])==ts[j]
                and all(int(r[k+'_ts_ns'])==ts[j] for k in meta['algorithms'])):raise ValueError(f'第 {j+1} 帧绑定错误')
    marks={}
    for e in meta['events']:
        if e['accepted'] and e['event'] in EVENTS:
            i=e['frame']
            if not (1<=i<=n and ts[i-1]==e['ts_ns'] and e['trial_id']==path.name):raise ValueError('事件帧绑定错误')
            marks[i]=EVENTS[e['event']]
    frames=np.memmap(path/'frames.bgr',mode='r',dtype='u1',shape=(n,h,w,c))
    return meta,rows,frames,(ts-ts[0])/1e9,marks

class Overlay:
    def __init__(self,m,shape,n,marks):
        self.keys=list(m['algorithms']);self.marks=marks;self.n=n
        h,w=shape[:2];self.scale=min(880/w,530/h);self.size=round(w*self.scale),round(h*self.scale)
        self.left=20+(880-self.size[0])//2;self.top=355-self.size[1]//2
        self.bg=Image.new('RGB',(1280,720),'#0b1926');d=ImageDraw.Draw(self.bg)
        kind='模拟' if m['simulated'] else '实物录像'
        d.text((22,18),kind+'   /   '+m['build']+'   /   '+m['case']+'   '+m['scenario'],font=font(26),fill='#f3f8fe')
        d.text((22,62),m['trial_id']+'     '+m['state']+'   ·   仅复现记录，锁定不代表身份正确',font=font(18),fill='#a9bfd4')
        for j,k in enumerate(self.keys):
            y=102+j*130;col=COLORS[k];d.rectangle((923,y,1258,y+119),fill='#162f44');d.rectangle((923,y,928,y+119),fill=col)
            d.text((941,y+9),m['algorithms'][k],font=font(21),fill=col)
        d.line((20,642,1258,642),fill='#324d62',width=5)
        for i in marks:
            x=20+round(1238*(i-1)/max(n-1,1));d.line((x,631,x,653),fill='#ffca79',width=3)
        d.text((22,664),'标记为操作提示或人工确认，并非物体实际出现时间。深度为光轴方向测量值。',font=font(18),fill='#abc2d6')
    def draw(self,im,r,sec):
        image=self.bg.copy();image.paste(Image.fromarray(cv.cvtColor(cv.resize(im,self.size,interpolation=cv.INTER_LINEAR),cv.COLOR_BGR2RGB)),(self.left,self.top))
        d=ImageDraw.Draw(image);i=int(r['frame']);phase=self.marks.get(i,PHASE.get(r['phase'],r['phase']))
        d.text((927,19),f'第 {i} / {self.n} 帧     {sec:.3f} s',font=font(23),fill='white');d.text((927,56),phase,font=font(21),fill='#ffcf79')
        for j,k in enumerate(self.keys):
            def value(s):return r[k+'_'+s]
            y=102+j*130;col=COLORS[k];z=value('z_m');s=value('state');state='仅图像' if s=='LOCK' and not z else STATES.get(s,s)
            d.text((1150,y+10),state,font=font(20),fill=col if s=='LOCK' else '#ffd690')
            depth=f'{float(z)*100:.1f} cm' if z else '—'
            d.text((941,y+47),f"深度 {depth}     再失锁 {value('re_losses')} 次",font=font(18),fill='white')
            d.text((941,y+81),value('reason')[:32],font=font(17),fill='#b6ccdf')
            if value('box'):
                x,t,b,v=ast.literal_eval(value('box'));off=3*(len(self.keys)-1-j)
                # Outward offsets distinguish coincident outlines; raw coordinates remain in CSV.
                d.rectangle((self.left+x*self.scale-off,self.top+t*self.scale-off,self.left+b*self.scale+off,self.top+v*self.scale+off),outline=col,width=3)
        x=20+round(1238*(i-1)/max(1,self.n-1));d.line((20,642,x,642),fill='#5ce9ac',width=5);d.ellipse((x-6,636,x+6,648),fill='white')
        d.text((975,664),'同色框对应右侧算法，框线错开显示',font=font(16),fill='#abc2d6')
        return cv.cvtColor(np.asarray(image),cv.COLOR_RGB2BGR)

def encode(file,size,fps,frames,render):
    for backend,codec in [(cv.CAP_MSMF,'H264'),(cv.CAP_FFMPEG,'mp4v')]:
        writer=cv.VideoWriter(str(file),backend,cv.VideoWriter_fourcc(*codec),fps,size)
        if not writer.isOpened():continue
        try:
            for i,frame in enumerate(frames):writer.write(render(i,frame))
        finally:writer.release()
        cap=cv.VideoCapture(str(file),cv.CAP_FFMPEG);count=0
        try:
            rate=cap.get(cv.CAP_PROP_FPS)
            while True:
                ok,decoded=cap.read()
                if not ok or decoded.shape[:2]!=size[::-1]:break
                count+=1
        finally:cap.release()
        if count==len(frames) and abs(rate-fps)<.02:return dict(codec=codec,fps=rate,frames=count,size=size)
    raise IOError('视频编码或回读不完整：'+file.name)

def export(path,destination=None):
    path=Path(path);out=destination or path/'video';out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError('已有录像，未覆盖：'+str(out))
    m,rows,frames,times,marks=load(path);n=len(rows);h,w=frames.shape[1:3]
    fps=round((n-1)/times[-1],3) if n>1 else 14.
    if not 0<fps<=240:raise ValueError('时间戳帧率异常')
    overlay=Overlay(m,frames.shape[1:],n,marks)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='encoding_') as tmp:
        work=Path(tmp)/'video';work.mkdir()
        raw=encode(work/'original.mp4',(w,h),fps,frames,lambda i,im:im)
        review=encode(work/'review.mp4',(1280,720),fps,frames,lambda i,im:overlay.draw(im,rows[i],times[i]))
        with (work/'index.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['frame','ts_ns','elapsed_s','mp4_s','phase','event'])
            for i,r in enumerate(rows):writer.writerow([i+1,r['ts_ns'],f'{times[i]:.9f}',f'{i/review["fps"]:.6f}',r['phase'],marks.get(i+1,'')])
        info=dict(source=str(path),trial=m['trial_id'],build=m['build'],simulated=m['simulated'],state=m['state'],reason=m['reason'],
                  raw=raw,review=review,events=marks,elapsed_s=times[-1],timing='CFR: one frame per frames.csv row; ts_ns is authoritative',
                  renderer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (work/'video.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),'utf8')
        page=Path(__file__).with_name('player.html').read_text('utf8');title=('模拟 · ' if m['simulated'] else '实物 · ')+m['trial_id']+' / '+m['state']
        page=page.replace('@TITLE@',escape(title)).replace('@FPS@',str(review['fps'])).replace('@TIMES@',json.dumps(times.round(6).tolist())).replace('@MARKS@',json.dumps(marks,ensure_ascii=False))
        (work/'play.html').write_text(page,'utf8');work.rename(out)
    return out
