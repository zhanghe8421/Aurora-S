"""Generate portable comparison sheets from verified V15.5-E replays, not window screenshots."""
import base64,csv,json,statistics as st
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/v15_5e'

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def sheet(label,rows,source):
    sample=max(range(1,len(rows)),key=lambda i:float(rows[i]['D0_step_mm']))
    r=rows[sample];tags=['D0','D3','D7'];vals=[[float(a[m+'_mm']) for a in rows] for m in tags]
    colors=['#3473b6','#bc670c','#007968'];ink='#102e45';muted='#506779';warn='#bb3722'
    img=Image.new('RGB',(1400,970),'#f0f5f8');d=ImageDraw.Draw(img)
    def tx(x,y,s,size=22,col=ink,anchor='lm',bold=False):
        d.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',size),fill=col,anchor=anchor)
    tx(42,45,'Aurora S   /   '+label+'     静止纸盒深度对照',34,ink,bold=True)
    tx(1358,44,'V15.5-E    ·    历史实机数据回放',22,muted,'rm')
    for rect in [(36,92,700,520),(720,92,1364,520),(36,540,1364,927)]:d.rounded_rectangle(rect,18,'white')
    with np.load(source/'raw.npz') as a:
        idx=sample+1;assert int(a['ts_ns'][idx])==int(r['ts_ns']);im=Image.fromarray(cv.cvtColor(a['bgr'][idx],cv.COLOR_BGR2RGB))
    tx(58,125,f'第 {idx} 帧   /   本段原始深度跳变最大处',24,bold=True)
    tx(674,125,r['zone'],18,colors[2],'rm',True)
    im=im.resize((624,336));img.paste(im,(56,160));x,y,e,b=json.loads(r['box'])
    def rect(x,y,e,b,c):d.rectangle((56+x*1.5,160+y*1.5,56+e*1.5,160+b*1.5),outline=c,width=2)
    for q,col in [(.44,'#ffca71'),(.82,'#ff846e')]:rect(208*(1-q),112*(1-q),208*(1+q),112*(1+q),col)
    rect(x,y,e,b,'#51e0bf')
    for u in np.linspace(x+(e-x)/4,e-(e-x)/4,3).round():
        for v in np.linspace(y+(b-y)/4,b-(b-y)/4,3).round():
            xx,yy=56+1.5*(u+.5),160+1.5*(v+.5);d.ellipse((xx-2,yy-2,xx+2,yy+2),fill='#36f4bb',outline=ink)
    tx(745,125,'光轴深度 Z  /  mm',24,bold=True)
    risk=r['D7_state']=='CAUTION';tx(1335,125,'D7 存疑 · 仅显示' if risk else 'D7 正常候选',20,warn if risk else colors[2],'rm',True)
    for xx,t in zip([1000,1160,1330],['当帧读数','帧间变化量','全段标准差']):tx(xx,176,t,18,muted,'rm')
    for k,m in enumerate(tags):
        yy=214+40*k;tx(745,yy,['D0 原始','D3 卡尔曼','D7 自适应'][k],21,colors[k],bold=True)
        for xx,v in [(1000,vals[k][sample]),(1160,float(r[m+'_step_mm'])),(1330,st.pstdev(vals[k]))]:tx(xx,yy,f'{v:.2f}',22,colors[k],'rm',True)
    d.line((747,327,1335,327),fill='#d7e3ea');tx(745,363,'九点深度',22,ink,bold=True);tx(745,405,'按画面位置排列',17,muted);tx(745,441,'单位：mm',17,muted)
    for k in range(9):
        xx=993+135*(k%3);yy=366+k//3*49;d.rounded_rectangle((xx-62,yy-20,xx+62,yy+20),6,'#e6f4ef');tx(xx,yy,f"{float(r[f'p{k+1}_mm']):.2f}",20,colors[2],'mm')
    tx(58,576,'三路深度曲线  /  mm',24,bold=True);tx(1340,576,'圆圈：原始跳变超过 10 mm     ·     菱形：D7 存疑',19,muted,'rm')
    low=min(map(min,vals));high=max(map(max,vals));mid=(low+high)/2;span=max(4.,(high-low)*1.15)
    X=lambda i:161+i*1150/89;Y=lambda v:739-(v-mid)*221/span
    for k in range(-2,3):
        v=mid+k*span/4;yy=Y(v);d.line((161,yy,1311,yy),fill='#dbe5ec',width=2);tx(140,yy,f'{v:.1f}',18,muted,'rm')
    d.line((X(sample),620,X(sample),854),fill='#728b98',width=2)
    for k,vs in enumerate(vals):d.line([(X(i),Y(v)) for i,v in enumerate(vs)],fill=colors[k],width=4)
    for i,a in enumerate(rows):
        x=X(i);y=Y(vals[0][i]);z=Y(vals[2][i])
        if int(a['D0_jump']):d.ellipse((x-7,y-7,x+7,y+7),outline=warn,width=3)
        if a['D7_state']=='CAUTION':d.polygon([(x-6,z),(x,z-6),(x+6,z),(x,z+6)],fill=warn)
    for i in [1,15,30,45,60,75,90]:tx(X(i-1),881,str(i),19,muted,'mm')
    tx(57,881,'帧序号',18,muted);tx(42,949,'依据校正图和同时间戳日志重绘，非界面截图。各图纵轴独立缩放；距离输出有效不代表绝对精度。',18,muted)
    dest=OUT/(label+'.png');img.save(dest);Image.open(dest).verify();return dest

verification=json.loads((OUT/'verification.json').read_text('utf8'));sources=read(ROOT/'results/v15_5/review_20261223_A01_B03/trials.csv');parts={}
for t,ref in zip(verification['recordings'],sources):
    label=t['label'];assert label==ref['label'];rows=read(Path(t['origin'])/'comparison.csv')[1:];assert len(rows)==90
    file=sheet(label,rows,ROOT/'results/v15_5'/ref['source']);parts[label]=base64.b64encode(file.read_bytes()).decode()
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Aurora S | V15.5-E 回放预览</title><style>body{margin:20px auto;padding:0 16px;max-width:1120px;font:16px/1.7 'Microsoft YaHei',sans-serif;color:#102e45}nav{position:sticky;top:0;padding:12px 0;background:white}a{color:#006b60;text-decoration:none;padding:4px 9px;border:1px solid #bbdbd3;border-radius:6px;display:inline-block;margin:3px}img{width:100%;scroll-margin-top:90px}h2{margin:0}</style><h2>近距离追踪 · 六组实机回放</h2><p>A 组为 30 cm，B 组为 40 cm（外壳参考距离）。三路使用同一个目标和时间戳。每段 90 帧，图中标出该段最大原始跳变发生时的读数，供离线复核。D7 存疑时仍显示数值，但候选栏留空。未连接相机或驱动机器人。</p><nav>查看试次　'''+''.join(f'<a href="#{k}">{k}</a>' for k in parts)+'</nav>'+''.join(f'<img id="{k}" alt="{k} 同步实机深度对照" src="data:image/png;base64,{parts[k]}">' for k in ['B02','B01','B03','A01','A02','A03'])+'</html>'
(OUT/'preview.html').write_text(page,'utf8');print('Verified six image sheets:',OUT)
