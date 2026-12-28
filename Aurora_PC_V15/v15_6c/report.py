"""Report for the frozen 24 December paired recordings. No live camera."""
from paired import ROOT,OUT,read,rows
import numpy as np,base64,statistics as st
from PIL import Image,ImageDraw,ImageFont
import ast
r=rows(OUT/'paired.csv');tl=rows(OUT/'timeline.csv');stress=rows(OUT/'stress.csv');gui=read(OUT/'gui.json')
assert len(r)==20 and len(tl)==3162 and len(stress)==36 and gui['simulated']
D={(x['group'],x['trial'],x['method']):x for x in r};assert len(D)==20
pos=[[D['return_proxy',str(i),m] for i in range(2,7)] for m in 'BC'];B,C=pos
assert all(x['result']=='recovered' for s in pos for x in s)
assert all(sum(int(x['window']) for x in r if x['group']!='return_proxy' and x['method']==m)==437 for m in 'BC')
assert sum(int(x['window_candidates'])+int(x['window_locks']) for x in r if x['group']!='return_proxy')==0
img=Image.new('RGB',(1400,795),'white');draw=ImageDraw.Draw(img);ink='#153651';muted='#4b6578';cb='#037663';cc='#2464b1';warn='#ad4820'
def text(x,y,s,n=22,col=ink,a='lm',bold=False):
    draw.text((x,y),s,anchor=a,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',n),fill=col)
text(48,48,'A03 回放  /  目标外观重现后，多久能连续确认？',33,ink,bold=True)
text(50,102,'从参考区域纹理重现到连续 3 帧输出复核，单位 ms。越短越快。',23,muted)
for k,(name,col) in enumerate([('严格版 B',cb),('实验版 C',cc)]):
    x=945+205*k;draw.rounded_rectangle((x,92,x+39,110),6,col);text(x+50,101,name,21,col)
for j,(b,c) in enumerate(zip(B,C)):
    y=175+j*82;text(48,y,'片段 0'+b['trial'],22,ink,bold=True);text(157,y,b['proxy_s']+' s',19,muted)
    for k,(v,col) in enumerate([(b,cb),(c,cc)]):
        x=278;x2=x+int(v['confirm_ms'])*1.10;yy=y+(-14 if k==0 else 14);draw.rounded_rectangle((x,yy-9,x2,yy+9),5,col);text(x2+12,yy,v['confirm_ms'],19,col)
text(50,577,'只有片段 06 提前 219 ms。下图为该段第 79 帧的算法状态。',23,ink,bold=True)
q=ROOT/'runs/20261224_085012_352338_F06_LIVE'/C[-1]['source'];assert q.exists()
with np.load(q/'raw.npz') as a:
    t=a['arrival_s'];g=a['rgb'];idx=78
    for j,k in enumerate([20,64,idx,81]):
        x=50+335*j;y=613;im=Image.fromarray(g[k][30:100,158:297]).resize((278,140),Image.Resampling.NEAREST);img.paste(im,(x,y))
        tags=[]
        for m,col,offset in [('B','#45f6b7',0),('C','#4ebaff',4)]:
            v=next(x for x in tl if x['group']=='return_proxy' and x['trial']=='6' and x['method']==m and int(x['frame'])==k+1)
            assert int(v['ts_ns'])==a['ts_ns'][k];tags.append(m+':'+v['state'])
            if v['box']:
                u,vv,w,h=ast.literal_eval(v['box']);draw.rectangle((x+2*(u-158)-offset,y+2*(vv-30)-offset,x+2*(w-158)+offset,y+2*(h-30)+offset),outline=col,width=2)
        text(x+139,773,f'{k+1}  '+ '    '.join(tags),16,ink,'mm')
img.save(OUT/'return.png');Image.open(OUT/'return.png').verify()
def table(head,items):return '<div><table><tr>'+''.join('<th>'+s+'</th>' for s in head.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in items)+'</table></div>'
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V15.6-C 目标返回与拒绝对照</title><style>body{max-width:1030px;margin:34px auto;padding:0 20px;color:#18344a;font:16px/1.78 'Microsoft YaHei',sans-serif}small,b,a{color:#006d61}h1,h2{line-height:1.4}h2{font-size:21px;margin-top:30px}table{width:100%;font-size:14px;border-collapse:collapse}th,td{padding:8px;text-align:right;border-bottom:1px solid #dae2eb;white-space:nowrap}th{background:#edf5f6}div{overflow:auto}img{width:100%}p,table,img{break-inside:avoid}.lead{background:#edf5f4;padding:12px 18px}</style><small>V15.6-C　/　Aurora S 历史实机记录 · PC 离线比较与模拟界面</small><h1>原目标回来时，怎样减少不必要的等待？</h1><p class="lead"><b>保持 B 为基准，C 仅并行观察。</b> 两版均找回了 5 段可比较的原位置候选。只有 1 段提前，不能宣称普遍提升。4 段移走或替换记录未观察到重新接管。合成的完全相同替身仍能骗过两版。</p>
<p>B 与 C 均采用多尺度、至少 3 个外观与深度支持、连续 4 帧恢复确认，冲突后保留 0.5 秒冷却。C 在冷却内只积累最多 3 帧连续一致证据，冷却后仍需新观测；不提前输出。竞争歧义也触发冷却。超时 RESELECT 后不得原地自动重选。界面标记不会进入算法判断。</p><h2>1　返回片段：同框、同帧、同一可见时窗</h2>'''
html+='<img alt="回放确认时间及实机图像" src="data:image/png;base64,'+base64.b64encode((OUT/'return.png').read_bytes()).decode()+'">'
html+='''<p>图中片段 06 第 79 帧，B 刚开始累计确认，C 已结束冷却并再次验证通过；第 82 帧两者都锁定。为防止单帧重现虚高，表中另按连续 3 帧有框且重叠比不低于 0.60、固定框纹理相似度不低于 0.90 的第 3 帧计时。这是评估者的判据，与内部 4 帧确认不是同一概念。图为历史校正图局部叠加，非新实测截图。</p>'''
html+=table('片段|估计遮挡 s|B 确认 ms|C 确认 ms|B 距离候选 ms|C 距离候选 ms|B / C 重现后对齐帧',[[b['trial'],b['proxy_s'],b['confirm_ms'],c['confirm_ms'],b['depth_ms'],c['depth_ms'],b['aligned']+' / '+c['aligned']+'（共 '+b['post']+'）'] for b,c in zip(B,C)])
html+='''<p>两版平均确认时间 393.6 → 349.8 ms；中位数均 266 ms。距离候选要求再满足 D7 输出条件，均值 509.2 → 468.6 ms。沿用 A03 历史时窗，按 PC 收帧时间计，不是物理端到端延迟。第 1 段出现两次遮挡，保留逐帧回放、不参与单事件均值。基于初始帧重建两版模板，非原会话实时状态复制。</p><h2>2　移走和替换：分别检查失锁后的输出</h2>'''
html+=table('用户报告的操作|计划秒数|历史窗口帧数|B / C 锁定帧|B / C 距离候选帧',[[label,b['seconds'],b['window'],b['window_locks']+' / '+c['window_locks'],b['window_candidates']+' / '+c['window_candidates']] for group,label in [('absent','原物移走'),('replacement','相似物替换')] for i in ['1','2'] for b,c in [(D[group,i,'B'],D[group,i,'C'])]])
html+='''<p>按 A04 同一批记录首次失锁至片段结束统计。437 帧包含遮挡与等待重选，不能视作 437 次替换，也不能当作 437 帧均有替身。操作时刻未与原窗口绑定，身份标签依据操作者的顺序说明，不据此计算正式误锁率。十段共 1,591 帧，扣除各段首帧，每版评价 1,581 帧。</p><h2>3　合成反例与界面测试</h2>'''
html+=table('构造场景|B / C 错锁帧|B / C 最终状态',[[label,str(b['wrong_lock'])+' / '+str(c['wrong_lock']),b['last']+' / '+c['last']] for key,label in [('absent','物体不再返回'),('two_tied','两个等强替身'),('clone_far','同图案远 17 cm'),('clone_same','同位置、同深度、同图案替身'),('back7','7 秒后返回')] for b,c in [[r for r in stress if r['case']==key]]])
html+='''<p>18 个构造情形各比较两版，每例 154 个评价帧。完全相同替身使两版各误锁 113 帧，不能用于无人干预控制。真实场景下一步需同一纸盒配对测试，至少分开原物返回、空场、同款替换，另用外部标记或独立机位核验。</p>'''
html+=table('模拟流程|已存帧|记录结果|原因',[[x['case'],x['frames'],x['status'],x['reason']] for x in gui['trials']]);html+='''<p>成功流程必须确认后再完整记录至少 6 秒，延迟确认、撤销、重复点击、断流均有检查。状态 COMPLETE 仅指流程完整。以上不含新版硬件在线测试。<a href="paired.csv">配对结果</a> · <a href="timeline.csv">逐帧状态</a> · <a href="stress.csv">合成分项</a> · <a href="gui.json">界面验证</a></p></html>'''
(OUT/'report.html').write_text(html,'utf8');print('Report verified',OUT)
