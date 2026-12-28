"""HTML evidence for the 2026-12-26 physical session. Does not change recorded sources."""
from pathlib import Path
import sys,re,os,html
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_12.audit_round1 import read,ROOT,SESSION,OUT,IDS,TAGS,NEW,Foreground,load,cv,np,save,filter_depth
from v15_12.videos import font
from PIL import Image,ImageDraw

def table(head,items):
    return '<div><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(q)+'</td>' for q in item)+'</tr>' for item in items)+'</tbody></table></div>'

def evidence(p):
    class Trace(Foreground):
        def _compete(self,c,g,z,elapsed):
            why=super()._compete(c,g,z,elapsed)
            if why=='insufficient':self.trace.append((self.ts,c[-1],c[-2],len(self.panels.get(c[-1],[]))))
            return why
    meta,rows,images,t,ev=load(p);depth=np.memmap(p/'depth.f32',mode='r',dtype='<f4',shape=(len(rows),224,416))
    model=Trace();model.trace=[]
    with np.load(p/'selection.npz') as seed:
        g=cv.cvtColor(seed['bgr'],cv.COLOR_BGR2GRAY);model.select(int(seed['ts_ns']),g,seed['z_m'],meta['roi'])
    for i,row in enumerate(rows):
        e=model.update(int(row['ts_ns']),cv.cvtColor(images[i],cv.COLOR_BGR2GRAY),filter_depth(depth[i]));assert e.state==row[NEW+'_state'] and e.reason==row[NEW+'_reason']
    assert len(model.trace)==38 and not model.panels and all(a[2] is not None for a in model.trace)
    save(OUT/'tile_trace.json',dict(columns=['timestamp_ns','scale','depth_m','available_panel_set_size'],events=model.trace))
    x,y,r,b=meta['profile']['selected'];img=Image.fromarray(g).convert('RGB');fig=Image.new('RGB',(1136,437),'#0c2131');draw=ImageDraw.Draw(fig)
    for j,(title,frame) in enumerate([('初选帧 · 纹理分区',img),('第 106 帧 · 旧版恢复',Image.fromarray(cv.cvtColor(images[105],cv.COLOR_BGR2RGB))),('第 250 帧 · 人工确认',Image.fromarray(cv.cvtColor(images[249],cv.COLOR_BGR2RGB)))]):
        l=18+374*j;fig.paste(frame.crop((x-15,y-15,x+55,y+55)).resize((350,350),Image.Resampling.NEAREST),(l,53));draw.text((l,10),title,fill='white',font=font(21))
    std=[]
    for v in (5,20):
        for u in (5,20):
            q=float(g[y+v:y+v+15,x+u:x+u+15].std());std.append(round(q,2));l=18+(u+15)*5;top=53+(v+15)*5;col='#67efc6' if q>=6 else '#ffb253';draw.rectangle((l,top,l+74,top+74),outline=col,width=2);draw.text((l+12,top+24),f'{q:.1f}',font=font(19),fill=col,stroke_width=2,stroke_fill='#071727')
    fig.save(OUT/'E09.png');return std

raw=read(OUT/'audit.json');runs=[a for a in raw['trials'] if a['state']=='COMPLETE'];gui=read(ROOT/'results/v15_12/fixed_ui.json');std=evidence(SESSION/IDS[-1]);assert sum(a['n'] for a in runs)==2144 and len(runs)==7
series={(r['case'],r['method']):r for r in raw['algorithms'] if 'screen' in r}
def disp(a):return ('第 %d 帧'%a['first']) if a['first'] else '未接管' if a['case']=='E07' else '未恢复'
page="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Aurora S · V15.12 第一轮实物复核</title><style>body{max-width:1050px;margin:32px auto;padding:0 16px;font:16px/1.75 'Microsoft YaHei',sans-serif;color:#15344a;background:#f1f6fa}section,header{background:white;padding:16px 24px;margin:14px 0;border-radius:10px;border:1px solid #dbe5ea}h1,h2{line-height:1.35}h2{font-size:21px}small{color:#4a6377}a,b{color:#006b62}table{border-collapse:collapse;width:100%;font-size:15px}th,td{border-bottom:1px solid #dee9ef;padding:8px;text-align:left}th{background:#14334b;color:white}div{overflow:auto}img{width:100%}aside{padding:10px 15px;border-left:4px solid #d68518;background:#fff3e0}</style>
<small>AURORA S　/　PC 实物采集　/　2026-12-26　/　V15.12-E.1</small><h1>自动选框能帮助前后移动恢复，但可能选中纹理不足的区域</h1>
<header>7 次完整实验、2,144 帧，另有 1 段 E09 人工中止、232 帧。8 段的原画与对照共 16 个 MP4 均逐帧解码，校验索引并与原画或按日志重绘的画面对比；三版重放非耗时字段一致。录像是有损副本，身份未作逐帧人工标注。<p>E01、E08 没有实物记录。原界面把固定时长传给遮挡时长校验，已用单独入口修正并完成模拟界面测试。实物需补测，未更改旧算法。</p></header>
<section><h2>01　同帧结果 · 点击编号回放</h2>"""
items=[]
for a in runs:
    c=a['case'];v=series[c,NEW];items.append([f'<a href="{a["link"]}">{c}</a>',a['n'],*[disp(series[c,k]) for k in TAGS],f"{v['post_lock']}/{v['post_frames']}",v['post_candidate']])
page+=table(['实验','帧数',*TAGS,'新版确认后锁定','新版距离候选帧'],items)
page+="""<p>E02、E03、E04 三版均恢复；E05、E06 仅 V15.11 恢复；E09 只有两旧版恢复。六次要求恢复的记录中，V15.11 为 5/6，两旧版各 4/6。E07 单列，不纳入恢复率。上述为算法锁定，不是身份正确率。</p><p>E05、E06 首次恢复后分别锁定 257/257、158/158 帧。将 V15.11 修正框交给 V15.10 后，两次同样在 115、117 帧恢复；关闭附加复核的离线对照也相同。主要改善来自选区，而非单纯改变确认阈值。</p></section>
<section><h2>02　E09 为什么失败？</h2><img src="E09.png" alt="E09 选框模板的四个区域与旧版恢复和确认帧局部图像">"""
page+=f'<p>初始修正框为 40×40 像素，四个复核区灰度标准差为 {std}。算法要求至少三区达到 6，只有上方两区达到。所有尺度都没建成复核区组合，虽然选框质量为 92.1 分，仍有 38 帧候选因复核材料不足被拒绝。这里不是实际获得 0 票，而是没有可用的三分区组合。</p>'
page+="""<p>离线只关闭附加复核后，第 103 帧恢复，确认后锁定 85/85 帧。该对照用于诊断，不建议直接关闭安全检查。下一步先让开录前评分显式包含复核分区可用性，或回退到有效的原框，并重新验证同距离替换。</p></section><section><h2>03　深度、时间与记录质量</h2>"""
page+=table(['实验','遮挡提示 / s','区域变化至稳定 / s','前→后深度 / cm','前景占比','跳过帧','三版处理 P95 / ms'],[[a['case'],a['cue_s'],a['proxy_s'],f"{a['pre_cm']} → {a['post_cm']}",f"{a['coverage']:.1f}% → {a['fill']:.1f}%",a['skipped'],a['pair_p95_ms']] for a in runs])
page+="""<p>所有正式试次均设为 3 秒。提示间隔和自动区域变化跨度不能当作实际完全遮挡时长。深度取初始修正框中心 16×16 像素，限 22–55 cm，至少半数有效；先按帧取中位，再对前 30 帧及人工确认后的各帧取中位。不是标尺真值，也不是算法输出距离。仅 E06 处理期间跳过 3 帧，未补帧。</p>
<aside>E07 替换前后固定区域约相差 0.66 cm。人工确认后仍有 98 帧、6.93 秒有效搜索；三版均无重新接管，无距离候选。满足本项目单次观察时间要求，不能推断所有相似物都能拒绝。</aside></section>
<section><h2>04　E01 / E08 界面修复 · 模拟验证</h2>"""
page+=table(['模拟场景','触发','计划 / s','实际提示间隔 / s','帧数'],[[q['case'],'按钮' if q['trigger']=='button' else '空格',q['planned'],q['actual'],q['frames']] for q in gui['trials']])
page+='<p>关闭旧窗口，重新运行 14 号实物入口，标题应含「录制修订 2」。两项均不遮挡。E01 静止 10 秒，E08 缓慢横移往返 12 秒，之后点蓝色标记、黄色确认并保持静止 6 秒。</p></section>'
page+='<section><h2>原始记录与复算</h2>'+f'<a href="{raw["trials"][6]["link"]}">另一次 E09 中止录像</a>　'+'　'.join(f'<a href="{p}">{name}</a>' for p,name in [('sessions.csv','采集核对'),('algorithms.csv','三版统计'),('ablation.csv','单项对照'),('tile_trace.json','E09 复核记录'),('../fixed_ui.json','界面回归')])+'</section></html>'
for href in re.findall(r'(?:src|href)="([^"]+)"',page):assert (OUT/href).is_file(),href
(OUT/'report.html').write_text(page,encoding='utf8');print('PASS',std,len(items))
