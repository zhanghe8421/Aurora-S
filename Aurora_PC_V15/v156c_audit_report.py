from v156c_audit_replay import *
from PIL import Image,ImageFont,ImageDraw
import base64
S=rows(OUT/'summary.csv');F=rows(OUT/'frames.csv');R=rows(OUT/'diagnostic.csv');assert len(F)==2425 and len(S)==8 and all(r['live_state_differences']=='0' for r in R if r['variant']=='default')
assert [r['key'] for r in S]==['1-C01','1-C02','1-C04','1-C05','2-C01','2-C02','2-C04','2-C05']
ink='#153852';muted='#51687b';green='#00785c';blue='#1569b0';red='#b74226';yellow='#bb810c'
def drawtext(x,y,s,size=20,col=ink,anchor='lm',bold=False):
    pen.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',size),fill=col,anchor=anchor)
def embed(name):
    p=OUT/name;img.save(p);Image.open(p).verify();return '<img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
def table(header,items):return '<div><table><tr>'+''.join('<th>'+s+'</th>' for s in header.split('|'))+'</tr>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in items)+'</table></div>'
img=Image.new('RGB',(1460,816),'white');pen=ImageDraw.Draw(img)
drawtext(42,41,'C02  移位返回   /   为什么第一轮没找回，第二轮又连续失锁？',32,ink,bold=True)
drawtext(42,92,'相机校正图局部放大。黄框是初始选区，蓝框是 C 版当帧实机输出，未画框表示没有锁定。',22,muted)
for j,(ix,ids,notes) in enumerate([(1,[20,107,136,331],['遮挡前','两版已停止搜索','移位纹理重新出现','保持等待重选']),(5,[20,129,141,218],['遮挡前','向左移位后首次锁定','深度冲突，再次失锁','第三次恢复'])]):
    meta,r,ts,im,dep=get(paths[ix]);x,y,b,h=meta['roi'];y0=140+j*328
    drawtext(45,y0,'第'+str(j+1)+'轮    '+('实机搜索 3.5 秒，到期未恢复' if not j else '实机搜索 6 秒，恢复后又中断两次'),22,ink,bold=True)
    for k,(num,note) in enumerate(zip(ids,notes)):
        row=r[num-1];xx=45+350*k;yy=y0+32;gray=cv.cvtColor(im[num-1],cv.COLOR_BGR2GRAY);view=Image.fromarray(gray[21:120,133:297]).resize((328,198),Image.Resampling.BILINEAR);img.paste(view,(xx,yy))
        def rect(box,c,off):
            u,v,e,f=box;pen.rectangle((xx+2*(u-133)-off,yy+2*(v-21)-off,xx+2*(e-133)+off,yy+2*(f-21)+off),outline=c,width=3)
        rect(meta['roi'],'#ffd256',0)
        if row['C_box']:rect(ast.literal_eval(row['C_box']),'#30beff',4)
        drawtext(xx+164,yy+222,f"第 {num} 帧   /   {float(row['arrival_s']):.2f} s   /   {row['C_state']}",18,muted,'mm');drawtext(xx+164,yy+255,note,21,ink,'mm')
contact=embed('C02.png')
img=Image.new('RGB',(1430,1000),'white');pen=ImageDraw.Draw(img);colors={'LOCK':green,'SEARCH':'#ddb04e','CONFIRM':blue,'RESELECT':'#a0aebc'}
drawtext(43,42,'V15.6-C   /   两轮实机追踪状态对照',32,bold=True)
for k,(m,title) in enumerate(zip(colors,['锁定','搜索','确认中','等待重选'])):drawtext(680+k*153,43,'■ '+title,21,colors[m],bold=True)
drawtext(43,93,'按片段收帧秒数对齐，白色短线标出场景重现线索，深色竖线标出操作者确认。B 为严格版，C 为实验版。',21,muted)
xt=lambda sec:260+float(sec)*38
for j in range(7):
 x=xt(5*j);pen.line((x,145,x,958),fill='#d6e1ea');drawtext(x,132,str(j*5)+' s',17,muted,'mm')
for k,a in enumerate(S):
 items=[x for x in F if x['key']==a['key']];top=168+k*98;label=['原位返回','移位返回','移走空场','相似替换'][k%4]
 drawtext(28,top+15,'第'+a['key'][0]+'轮  '+a['key'][2:],19,ink,bold=True);drawtext(28,top+48,label,19,muted)
 for j,m in enumerate(['B','C']):
  y=top+36*j;drawtext(224,y+13,m,20,ink,'mm',True)
  for u,v in zip(items,items[1:]):pen.rectangle((xt(u['arrival_s']),y,xt(v['arrival_s']),y+26),fill=colors[u[m+'_state']])
  for field,c in [('scene_proxy_s','white'),('confirm_s',ink)]:
   x=xt(a[field]);pen.line((x,y-1,x,y+27),fill=c,width=3)
 if k==3:pen.line((20,top+80,1400,top+80),fill='#c0d4e0',width=2)
drawtext(38,975,'白线按各类场景的图像和深度估计，不是身份真值。灰色表示等待重选，不表示仍在搜索。',19,muted)
timeline=embed('timeline.png')
items=[]
for m in S:
 label=m['key'];case=label[-3:];positive=case in ('C01','C02');status='未自动恢复' if label=='1-C02' else '恢复后又失锁两次' if label=='2-C02' else '恢复并保持' if positive else '未接管'
 items.append([label,m['frames'],m['C_loss_s'],m['scene_proxy_s'],m['B_first_restored_s'] or '—',m['C_first_restored_s'] or '—',str(m['C_post_lock'])+'/'+m['post_frames'],status])
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>V15.6-C 两轮实机复核</title><style>body{max-width:1080px;margin:35px auto;padding:0 20px;color:#193853;font:16px/1.76 'Microsoft YaHei',sans-serif}h1,h2{line-height:1.35}h2{font-size:22px;margin:34px 0 12px}b,small,a{color:#006b5d}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px 10px;white-space:nowrap;text-align:right;border-bottom:1px solid #d6e3ea}td:first-child,th:first-child{text-align:left}th,.lead{background:#edf6f6}.lead{padding:15px 18px}div{overflow:auto}img{width:100%}p,img,table{break-inside:avoid}</style><small>2026-12-24　/　Aurora S 实机 · PC 同帧记录 · 3 秒提示</small><h1>原物返回与身份拒绝：两轮 8 次实机复核</h1><p class="lead"><b>两版均在 4 次原物返回中有 3 次最终恢复，其中 2 次在首次恢复后一直保持。另 4 次移走或替换没有自动接管。</b> 区别主要在恢复速度，而不是最终锁定次数。当前主要瓶颈是移位返回时的搜索时限和恢复后的连续性。不要用最后 6 秒的结果代替全过程。</p>
<h2>1　原始数据核对</h2><p>按开始时刻排序，两轮均为 C01、C02、C04、C05。8 个唯一编号，48 条事件，2,425 帧。逐帧核对了校正图和深度文件尺寸、时间戳、选择编号、原始模板相似度、双确认与连续观察记录。每次人工确认后保留 6.07～6.13 秒，共 682 帧。确认前已经发生的恢复也计入本轮。3 秒指屏幕计划时长，不是独立实测遮挡时长。</p>'''
html+=table('轮次－场景|帧数|失锁 s|场景线索 s|B 初次恢复 s|C 初次恢复 s|C 确认后锁定|两版结局',items)
html+='<p>以上均为从本次开始起算的时间点，非时延。场景线索取绿色提示之后连续 3 帧满足条件的第一帧，方法见末尾。B 和 C 的最终状态与确认后锁定帧数一致。</p>'+timeline
html+='''<h2>2　恢复速度与连续性</h2>'''+table('试次|B / C 连续三帧有框 ms|B / C 连续三帧深度候选 ms|B / C 首次连续锁定帧|B / C 恢复次数',[[a['key'],*[str(a['B_'+m] or '—')+' / '+str(a['C_'+m] or '—') for m in ['scene_lock_ms','scene_depth_ms','first_streak','restore_count']]] for a in S if a['key'][-1] in '12'])
html+='''<p>从场景线索到连续输出的第 3 帧，按设备时间戳计算。C01 第一轮实验版更早 200 ms，第二轮相同。C02 第二轮实验版先恢复框，但距离候选反而晚 200 ms；早期距离多次被 D7 标为存疑。因此更早出框不代表可以更早进行距离控制。没有独立外部时码，不能作为端到端延迟。</p>'''+contact
html+='''<h2>3　为什么第一轮 C02 会失败？</h2><p>失锁前 24 帧中，23 帧框位置相同；最后一帧只有二维输出，左上角偏移 3.61 像素。按当前算法，与末帧左上角相比，历史最大偏移超过 3 像素，搜索时限由 6 秒变为 3.5 秒。两版在片段第 7.562 秒进入等待重选；第 9.344 秒才出现较强的新位置纹理和深度线索，已经晚约 1.78 秒。末段匹配峰相对原位置约右移 6 像素、上移 1 像素。</p>
<p><b>只改首次搜索时限的离线对照：</b>使用保存的初始化图和深度重建模板，使用重放首帧前一个名义帧间隔作为初始化时间，未能重建试验前空闲时间。默认参数下两段 C02、两版共 1,474 个状态与在线记录逐帧一致。仅将首个搜索期设为 6 秒，第一轮 C 于第 136 帧、B 于第 139 帧恢复候选并保持到结束。第二轮本来就是 6 秒，仍有两次再次失锁，进入搜索时均报告深度冲突。此复算只用于定位原因，不回写或改变在线结果。</p>
<h2>4　空场及替身</h2>'''
html+=table('场景|首次失锁后帧数|场景线索后仍搜索帧数|B / C 重新锁定帧|B / C 距离候选帧|末秒近物占比',[[a['key'],a['C_after_loss'],a['C_scene_search_frames'],a['B_after_locks']+' / '+a['C_after_locks'],a['B_after_candidates']+' / '+a['C_after_candidates'],a['tail_fixed_near_pct']+'%'] for a in S if a['key'][-1] in '45'])
html+='''<p>四次首次失锁后合计 934 帧，包含等待重选，不代表 934 次独立拒绝。两次替身场景线索出现后，算法还在搜索 43 和 48 帧，没有接管。不能外推为同款替身零误锁。操作员确认的是目标类别，不能代替逐帧身份标注。</p>
<h2>5　复核方法与建议</h2><p>近物像素指原始深度在 0.25～0.60 m 内。C01 以固定框初始纹理相关系数 ≥0.90、近物 ≥65% 判断；C02 用水平 ±64、垂直 ±30 像素局部匹配，峰值 ≥0.85 且匹配框近物 ≥65%。C04 和 C05 参考末 14 帧纹理中位模板，相关系数 ≥0.90，同时初始框近物分别 &lt;5% 和 ≥65%。均为事后复核线索，不参与在线算法。C02 第二轮首个候选框左移约 21 像素，最后回到初始位置附近；应另测停留在偏移处的目标。</p><p>下一步先离线比较稳健参考位置与单帧末位置的搜索时限，再做 C02 停在偏移处、C04 空场和 C05 替换的配对测试；不宜全局放宽阈值。原工作台与硬件参数未修改。</p><p><a href="summary.csv">八次汇总</a> · <a href="frames.csv">逐帧</a> · <a href="events.csv">事件</a> · <a href="transitions.csv">状态切换</a> · <a href="diagnostic.csv">时限对照</a> · <a href="diagnostic_timeline.csv">时限逐帧</a></p></html>'''
assert all((OUT/n).is_file() for n in ['summary.csv','frames.csv','events.csv','transitions.csv','diagnostic.csv','diagnostic_timeline.csv']);(OUT/'report.html').write_text(html,'utf8');print(OUT)
