"""Local E-series review. Run audit_supplement and roi_supplement first."""
from pathlib import Path
import sys,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_12.audit_supplement import *
from v15_9.video import encode,font
from v15_12.videos import STATES
from PIL import Image,ImageDraw
from fusion import Guard
from itertools import groupby
cv.setNumThreads(1)
rr=list(v.records.rows(OUT/'replay.csv')); windows=[]; gaps=[]; traces=[]
labels=['E01 中止','E01 静止','E08 第一次','E08 第二次']
for key,label in zip(IDS,labels):
    m,rows,ims,t,marks=load(SESSION/key);x,y,r,b=m['profile']['selected'];cx,cy=(x+r)//2,(y+b)//2
    d=np.memmap(SESSION/key/'depth.f32',mode='r',dtype='<f4',shape=(len(t),224,416))
    for i,a in enumerate(d[:,cy-8:cy+8,cx-8:cx+8]):
        z=a[np.isfinite(a)&(a>.10)&(a<3)]
        traces.append(dict(trial=key,frame=i+1,phase=rows[i]['phase'],s=round(float(t[i]),4),valid=len(z),center_cm=round(float(np.median(z))*100,3) if len(z)>=128 else None))
    for k in (*TAGS,v.NEW):
        if k==v.NEW and key==IDS[0]:continue
        if k==v.NEW:
            data=[q for q in rr if q['trial']==key and q['method']==k];guard=Guard()
            assert len(data)==len(rows)
            for q,a in zip(data,rows):
                assert q['ts_ns']==a['ts_ns']
                q['zone']=guard.update(ast.literal_eval(q['box']) if q['box'] else None,416,224,44,82)
        else:data=[dict(state=q[k+'_state'],reason=q[k+'_reason'],depth=q[k+'_z_m'],candidate=q[k+'_candidate_mm'],zone=q[k+'_zone'],box=q[k+'_box']) for q in rows]
        assert all(not a['candidate'] and a['zone']=='HOLD' for a in data if a['state']!='LOCK')
        for ok,ids in groupby(range(len(data)),lambda i:data[i]['state']=='LOCK'):
            j=list(ids);a=j[0];b=j[-1]+1
            if ok:continue
            gaps.append(dict(trial=key,method=k,start=a+1,last=b,n=b-a,reason=data[a]['reason'],resume=b+1 if b<len(data) else '',lost_s=round(float(t[b]-t[a]),3) if b<len(data) else '',start_s=round(float(t[a]),3),resume_s=round(float(t[b]),3) if b<len(data) else ''))
        for phase in ['ACTION','OBSERVE','ALL']:
            seq=[i for i,a in enumerate(rows) if phase=='ALL' or a['phase']==phase]
            if not seq:continue
            sub=[data[i] for i in seq];boxes=[ast.literal_eval(q['box']) for q in sub if q['box']];xx=[(x+r)/2 for x,y,r,b in boxes];yy=[(y+b)/2 for x,y,r,b in boxes]
            s=dict(trial=key,method=k,phase=phase,start=seq[0]+1,last=seq[-1]+1,n=len(seq),locked=sum(q['state']=='LOCK' for q in sub),output=sum(bool(q['candidate']) for q in sub),dx_px=np.ptp(xx),dy_px=np.ptp(yy),**dict(Counter(q['zone'] for q in sub)))
            for field,factor in [('depth',1000),('candidate',1)]:
                z=np.array([float(q[field])*factor if q[field] else np.nan for q in sub]);
                for col,num in [('median',np.nanmedian(z)),('std',np.nanstd(z)),('max_step',np.nanmax(abs(np.diff(z)))),('min',np.nanmin(z)),('max',np.nanmax(z))]:s[field+'_'+col+'_mm']=round(float(num),3)
            windows.append(s)
            if phase=='ACTION':print(label,k,s['locked'],s['output'],s['dx_px'],s['dy_px'])
table('windows.csv',windows);table('gaps.csv',gaps);table('patch.csv',traces)
for key in IDS:
    z=[a for a in traces if a['trial']==key and a['phase']=='ACTION' and a['center_cm']];print(key,max(z,key=lambda a:a['center_cm']))
print(gaps[-4:]);
# Same archived E08 frames, same V15.11 model, different initial coordinates.
s=next(s for s in v.sources()[0] if s['trial']==IDS[2]);m,sel,ts,frames,live=v.load(s);_,_,ims,t,_=load(SESSION/IDS[2]);x,y,r,b=m['roi'];obj=v.Foreground();obj.select(*sel[:3],(x+2,y,r+2,b));_,alt=v.observe(obj,frames,ts,m['selection'],43,43,s['confirmed'],False)
assert all(q['state']=='LOCK' for q in alt)
def draw(i,im):
    j=i+119;canvas=Image.new('RGB',(1280,496),'#102332');p=ImageDraw.Draw(canvas)
    p.text((22,12),f'E08 第一次    /    V15.11 同帧选框对照     ·     第 {j+1} 帧    {t[j]:.2f} 秒      /      约 1/3 速',font=font(23),fill='white')
    for n,(name,state,box) in enumerate([('原始选框 · 在线记录',live[j][NEW+'_state'],ast.literal_eval(live[j][NEW+'_box']) if live[j][NEW+'_box'] else None),('初始框右移 2 像素 · 离线回放',alt[j]['state'],alt[j]['box'])]):
        left=16+n*632;col='#77e9c5' if box else '#ffae76';patch=Image.fromarray(im[5:117,130:332,::-1]).resize((606,336),Image.Resampling.NEAREST);canvas.paste(patch,(left,106))
        p.text((left,63),name,font=font(22),fill='#cbe5f7');p.text((left+470,63),STATES[state],font=font(22),fill=col)
        if box:
            u,w,h,l=box;p.rectangle((left+3*(u-130),106+3*(w-5),left+3*(h-130)-1,106+3*(l-5)-1),outline=col,width=3)
        else:p.rectangle((left,106,left+605,441),outline=col,width=3)
    p.text((20,454),'原始图像同位置放大 3 倍。绿色框为算法输出；橙色边线表示暂停。锁定不等于身份已核实。',font=font(19),fill='#c9dbea')
    if j+1==168:canvas.save(OUT/'comparison.png')
    return np.array(canvas)[:,:,::-1].copy()
print(encode(OUT/'E08_slow.mp4',(1280,496),round(100/(t[219]-t[119])/3,3),ims[119:220],draw))

def grid(head,lines):
    return '<div><table><thead><tr>'+''.join('<th>'+c+'</th>' for c in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in line)+'</tr>' for line in lines)+'</tbody></table></div>'
html="""<!DOCTYPE html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Aurora S｜静止与低速往返复核</title><style>
body{font:16px/1.77 'Microsoft YaHei',sans-serif;max-width:1020px;margin:30px auto;padding:0 4%;color:#18324a;background:#f7fafb}h1{line-height:1.35}h2{margin-top:2em;border-top:1px solid #c4d5df;padding-top:18px}b,a,small{color:#006661}a{display:inline-block;margin-right:14px;text-underline-offset:4px}div{overflow-x:auto}table{white-space:nowrap;border-collapse:collapse;width:100%;background:white}th,td{padding:7px 11px;text-align:left;border-bottom:1px solid #dbe6ea}th{background:#133850;color:white}aside{background:#e1f3ed;padding:16px 20px;border-left:5px solid #13806e}video,img{width:100%;height:auto;display:block;margin:14px 0}summary{cursor:pointer}small{letter-spacing:1px}</style>
<small>AURORA S　/　V15.12　/　实物补测　2026-12-26</small><h1>纸盒静止时锁定稳定，移动时仍受初始选框影响</h1>
<aside>3 次完整实测共 1,093 帧，另有 1 次中止 259 帧。E08 第一次移动期间有 3 段失锁，第二次没有失锁。两次在操作确认后均锁定 85/85 帧，因此不能只用结束状态判断过程。</aside>
<h2>01　操作期间表现</h2><p>按原始日志 ACTION 字段统计，排除准备、等待确认与确认后观察。下表取工作台在线 V15.11；锁定帧指算法给出目标框，不等同于身份正确帧。距离候选指 D7 稳定器允许输出的帧，不是运动指令。</p>"""
names=dict(zip(IDS,labels));ac=[q for q in windows if q['phase']=='ACTION' and q['trial']!=IDS[0]]
html+=grid('实测|帧号|锁定帧|锁定占比|距离候选|双警戒框判定',[(names[q['trial']],f"{q['start']}–{q['last']}",f"{q['locked']}/{q['n']}",f"{100*q['locked']/q['n']:.2f}%",q['output'],' / '.join(k+' '+str(q[k]) for k in ('CENTER','WEAK','STRONG','HOLD') if k in q)) for q in ac if q['method']==NEW])
html+="""<p><b>E01：</b>10 秒静止窗口内，追踪框坐标不变。目标轴向深度中位数 395.40 mm，D7 候选中位数 395.45 mm；标准差由 1.80 降至 1.25 mm，最大相邻帧跳变由 5.77 降至 2.57 mm。名义位置 40 cm，不能据此标定绝对精度。全片 327 帧锁定，距离候选 325 帧。</p>
<p><b>E08：</b>两次锁定框中心的横向跨度均仅 5.5 像素（画面宽 416 像素）。按初始框中心固定 16×16 区域估计，第一次约 30.4 → 36.8 → 30.6 cm，第二次约 30.8 → 41.4 → 30.2 cm。主要覆盖前后往返，未验证大幅横移、强跟随或电机动作。起止取首尾各 30 帧中位数，中间取 7 帧滑动中位数最大值；固定区域不是目标真值。第二次第 151、154 帧虽有框，但深度稳定器标记谨慎，未输出距离候选。</p>
<h2>02　第一次往返：三次中断都始于外观匹配未通过</h2>"""
html+=grid('中断帧区间|从片头计时 / s|恢复帧|中断 / s|暂停帧',[(str(q['start'])+'–'+str(q['last']),str(q['start_s'])+'–'+str(q['resume_s']),q['resume'],q['lost_s'],q['n']) for q in gaps if q['method']==NEW and q['trial']==IDS[2]])
html+="""<p>以上按 V15.11 首个未锁定帧至重新锁定帧的设备时间戳计算，共 2.20 s。30 帧暂停均未输出距离候选；3 个恢复首帧重新初始化。三次中断起点的中心区域仍有 252、228、248 个有效深度像素（共 256），不支持把问题简单归因于整片深度缺失。没有逐帧身份真值，无法保证每次恢复均为原物体。</p>
<h2>03　同帧对照：仅改变初始框</h2><video controls preload=metadata poster=comparison.png src=E08_slow.mp4></video><a href=E08_slow.mp4>单独打开慢放 · 第 120–220 帧</a><a href=comparison.png>查看第 168 帧</a><p>两次 E08 分别使用本段的原始选取帧与相同后续图像、深度、时间戳。每次比较 8 种初始框和 2 个版本，共 32 组离线运行。表内为锁定帧数，不是 32 次独立实测。“交换”只借用另一次的坐标，不借用另一段图像。</p>"""
probe={(a['trial'],a['method'],a['roi']):a['locked'] for a in v.records.rows(OUT/'roi_sensitivity.csv')}
html+=grid('初始框|第一次 11 / 168|第一次 13 / 168|第二次 11 / 170|第二次 13 / 170',[[title]+[probe[key,k,i] for key in IDS[2:] for k in (v.OLD,v.NEW)] for i,title in zip('original left right up down in out other'.split(),['原框','左移 2 px','右移 2 px','上移 2 px','下移 2 px','各边内缩 2 px','各边外扩 2 px','交换两次框坐标'])])
html+="""<p>11 与 13 分别指 V15.11、V15.13。第一次初始框右移 2 像素可避免本片的三次失锁，上移则明显恶化；第二次向外扩框也会引入一次失锁。这里只能证明对选框敏感，不宜把固定偏移量当作修复。</p><h2>04　原始选框下的版本对照</h2>"""
html+=grid('算法|E01 锁定 / 候选|E08 第一次 锁定 / 候选|E08 第二次 锁定 / 候选',[[k+(' 离线' if k==v.NEW else ' 在线')]+[str(q['locked'])+' / '+str(q['output']) for q in ac if q['method']==k] for k in (*TAGS,v.NEW)])
html+="""<p>V15.13 在第一次第 196、197 帧取得 3 票外观、2 票深度，未满足至少 3 票深度的区域复核条件。最后一次恢复从第 199 帧推迟至 201 帧，约多等 0.13 s。没有证据表明本次更慢的恢复减少了误锁。暂时保留 V15.11 对照，不调整安全门槛。</p>
<h2>05　录像与可复算数据</h2><p>8 个 MP4 均完整解码。原片与逐帧原始图像、复核片与重新生成的叠加图逐帧对照；三算法非耗时字段重放一致，帧号、设备时间戳、事件和索引相符。完整记录未见工作台跳帧计数增加，最大相邻间隔约 133 ms，不代表传感器绝不丢帧。图像分析采用程序复算，不是人工逐帧身份裁决。</p>"""
for a in read(OUT/'audit.json')['trials']:
    key=a['trial'];base=a['link'][:-9];html+=f"<p><b>{names[key]}</b>　{a['created'][11:19]}　{a['n']} 帧　<a href='{a['link']}'>同步回放</a><a href='{base}original.mp4'>原片</a><a href='{base}review.mp4'>叠加片</a><a href='{key}.png'>关键帧</a></p>"
html+="""<p>中止的 E01 第 57 帧失锁，第 70 帧中心深度约 16.6 cm，第 164 帧回到约 40.7 cm，符合近处遮挡特征。第 141 帧已超时进入需重选状态，未完成静止确认，不计入正式样本。</p><p>合并既有 39 次与本次新增 3 次，V15.13 回归索引共 42 次、13,865 帧；其中 E 系列 9 个项目、10 次完整实测。仅对新增记录重放，未覆盖原结果。E01、E08 不计入遮挡返回成功率。</p>"""
for f,name in zip('windows gaps patch roi_sensitivity sessions replay regression sources excluded versions'.split(),['分窗口指标','失锁时间','局部深度','选框对照','录像校核','新增逐帧回放','合并回归结果','样本目录','排除记录','版本校验']):html+=f'<a href="{f}.csv">{name}</a>'
(OUT/'report.html').write_text(html+'</html>',encoding='utf8')
