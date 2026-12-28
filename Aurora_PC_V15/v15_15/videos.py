"""F-series export. Archive is read only. MP4s never feed back into tracking."""
import ast,csv,json,hashlib,tempfile,os,traceback,time
from pathlib import Path
from html import escape
import cv2 as cv,numpy as np
from PIL import Image,ImageDraw
from v15_9.video import font,encode,read
from v15_15.protocol import CASES,NEW,ROOT,check_row
COLORS={'V15.13':'#76c5ff','V15.14':'#5de7af'}
STATES={'LOCK':'锁定','SEARCH':'搜索','CONFIRM':'确认中','VERIFY':'位移复核','RESELECT':'需重选','UNAVAILABLE':'初始化失败'}
PHASE={'BASELINE':'准备','ACTION':'操作中','WAIT':'等待标记','PENDING':'等待确认','OBSERVE':'确认后观察'}
EVENTS={'COVER_CUE':'遮挡提示','UNCOVER_CUE':'撤板提示','MOVE_CUE':'开始移动','STOP_CUE':'停止移动','STILL_CUE':'保持静止','STILL_END':'静止结束'}
EVENTS.update({v[4]:v[3] for v in CASES.values()})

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
    for r in rows:check_row(r)
    marks={}
    for key,label in [('auto_lost','自动：区域变化'),('auto_visible','自动：区域稳定')]:
        frame=rows[-1][key]
        if frame:marks[int(frame)]=label
    for e in meta['events']:
        if e['accepted'] and e['event'] in EVENTS:
            i=e['frame']
            if not (1<=i<=n and ts[i-1]==e['ts_ns'] and e['trial_id']==path.name):raise ValueError('事件帧绑定错误')
            marks[i]=EVENTS[e['event']]+(' / '+marks[i] if i in marks else '')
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
        d.text((926,506),'V15.14  ·  选框与分级',font=font(19),fill='#69eab8')
        d.line((20,642,1258,642),fill='#324d62',width=5)
        for i in marks:
            x=20+round(1238*(i-1)/max(n-1,1));d.line((x,631,x,653),fill='#ffca79',width=3)
        d.text((22,664),'自动标记只代表区域变化，不能确认身份。深度为光轴方向测量值。',font=font(18),fill='#abc2d6')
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
        for q,col in ((.44,'#ffc458'),(.82,'#ff675c')):
            l,t=self.left,self.top;w,h=self.size
            d.rectangle((l+w*(1-q)/2,t+h*(1-q)/2,l+w*(1+q)/2,t+h*(1+q)/2),outline=col,width=1)
        assisted=int(r[NEW+'_witness']);refusal=r[NEW+'_refusal']
        txt=('备用前景接续' if assisted else '竞争冲突' if refusal=='rival' or r[NEW+'_competition']=='ambiguous' else '主模板' if r[NEW+'_state']=='LOCK' else '未锁定')
        d.text((926,375),txt+f"   连续 {r[NEW+'_assist_run']} 帧",font=font(20),fill='#ffcc74' if assisted or refusal else '#75e9bb')
        d.text((926,416),f"接续跨度 {float(r[NEW+'_assist_ms'])/1000:.2f} s    {r[NEW+'_d7']}",font=font(17),fill='white')
        d.text((926,452),f"中心深度支持 {float(r[NEW+'_depth_support']):.0%}   备用区{'已建' if r[NEW+'_witness_roi'] else '无'}",font=font(17),fill='white')
        if r['phase']=='BASELINE':
            for field,col in [('manual_roi','#ffbb53'),('corrected_roi','#5de7af')]:
                l,t,b,v=ast.literal_eval(r[field]);d.rectangle((self.left+l*self.scale,self.top+t*self.scale,self.left+b*self.scale,self.top+v*self.scale),outline=col,width=2)
            if r[NEW+'_witness_roi']:
                l,t,b,v=ast.literal_eval(r[NEW+'_witness_roi'])
                d.rectangle((self.left+l*self.scale,self.top+t*self.scale,self.left+b*self.scale,self.top+v*self.scale),outline='#e292ff',width=2)
        d.text((926,542),f"质量 {r['quality']}   前景 {float(r['fill']):.0%}   核心 {r['cores']}",font=font(18),fill='white')
        d.text((926,582),r[NEW+'_level']+'   /   '+r[NEW+'_zone'],font=font(21),fill='#ffce75')
        x=20+round(1238*(i-1)/max(1,self.n-1));d.line((20,642,x,642),fill='#5ce9ac',width=5);d.ellipse((x-6,636,x+6,648),fill='white')
        d.text((975,664),'同色框对应右侧算法，框线错开显示',font=font(16),fill='#abc2d6')
        return cv.cvtColor(np.asarray(image),cv.COLOR_RGB2BGR)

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
        page=(ROOT/'v15_9/player.html').read_text('utf8');title=('模拟 · ' if m['simulated'] else '实物 · ')+m['trial_id']+' / '+m['state']
        page=page.replace('@TITLE@',escape(title)).replace('@FPS@',str(review['fps'])).replace('@TIMES@',json.dumps(times.round(6).tolist())).replace('@MARKS@',json.dumps(marks,ensure_ascii=False))
        (work/'play.html').write_text(page,'utf8');work.rename(out)
    return out

def write_text(path,text):
    tmp=path.with_suffix('.tmp');tmp.write_text(text,encoding='utf8');tmp.replace(path)

class SessionVideos:
    def __init__(self,folder):
        self.folder=Path(folder);self.finished={};self.last=None;self.tried=set()
        self.status='等待录像';self.publish()

    def publish(self):
        links=[]
        for trial,info in self.finished.items():
            name=escape(trial.name);state=escape(info['state']);n=info['raw']['frames']
            links.append(f'<p><a href="{name}/video/play.html">{name} · 查看回放</a>　{state} / {n} 帧　<a href="{name}/video/original.mp4">原画</a>　<a href="{name}/video/review.mp4">对照</a></p>')
        page='<!doctype html><meta charset=utf-8><title>实验录像</title><style>body{font:17px/2 Microsoft YaHei,sans-serif;background:#0d1e30;color:#e7f1ff;margin:5%}a{color:#6be2c6}p{border-bottom:1px solid #32556b;padding:10px}</style><h2>Aurora S　实验录像</h2>'+escape(self.folder.name)+'<br>每轮结束后生成。新录像请刷新本页。REVIEW 为待复核，非验收结论。<br>'+escape(self.status)+''.join(links)
        write_text(self.folder/'videos.html',page)
        write_text(self.folder/'video_status.json',json.dumps(dict(status=self.status,clips=len(links),updated=time.time()),ensure_ascii=False))

    def scan(self):
        for trial in sorted(self.folder.glob('F*/trial.json'),key=lambda p:p.parent.stat().st_ctime):
            p=trial.parent
            if p in self.tried:continue
            try:m=read(trial)
            except (OSError,ValueError):continue
            if m['state'] not in ('COMPLETE','REVIEW'):continue
            self.tried.add(p);self.status='正在生成 '+p.name;self.publish()
            try:
                dest=p/'video'
                if not dest.is_dir():export(p)
                info=read(dest/'video.json')
                if info['trial']!=p.name or any(not (dest/x).is_file() for x in ('original.mp4','review.mp4','play.html')):raise IOError('视频记录不完整')
                self.last=dest/'play.html';self.finished[p]=info;self.status='已生成 '+p.name
            except Exception:
                self.status='导出失败 '+p.name+'，请检查 video_error.txt'
                write_text(p/'video_error.txt',traceback.format_exc())
            self.publish()
