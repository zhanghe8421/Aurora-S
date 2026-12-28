from pathlib import Path
import csv,base64,statistics as st,json
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parents[1]/'results'/'v15_5d'
def read(s):
    with (P/(s+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
M={(r['run'],r['method']):r for r in read('metrics')};S=read('summary');F=read('traces');E=read('crossings');T=read('synthetic')
assert len(F)==13402 and len(S)==8 and len(T)==72
img=Image.new('RGB',(1440,1110),'white');d=ImageDraw.Draw(img);ink='#152f47';raw='#7889a0';teal='#007366';alert='#c04614'
def txt(x,y,s,n=24,c=ink,a='lm'):
    d.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n),fill=c,anchor=a)
txt(44,42,'Aurora S   |   原始深度与 D7 离线输出',36)
for x,c,name in [(698,raw,'原始深度'),(915,teal,'D7 显示深度'),(1175,alert,'存疑帧')]:
    d.line((x,43,x+42,43),fill=c,width=5);txt(x+54,42,name,22,c)
for i,(tag,lo,hi,step,x0,x1,title) in enumerate([('B01',385,415,5,1,90,'B-01   40 cm 第一次：前后读数仍有明显差异'),('B02',410,435,5,1,90,'B-02   40 cm 第二次：单帧跳变减弱'),('AXIS',280,440,40,29,59,'前后移动记录局部：比较距离变化时的响应')]):
    top=140+330*i
    def coord(r):return float(r['frame' if i<2 else 't'])
    seq=[r for r in F if r['run']==tag and x0<=coord(r)<=x1];X=lambda x:105+(x-x0)*1260/(x1-x0);Y=lambda v:top+204-(v-lo)*204/(hi-lo)
    txt(49,top-40,title,25);txt(1365,top-40,'光轴深度 Z（mm）',21,ink,'rm')
    for v in range(lo,hi+1,step):
        d.line((105,Y(v),1365,Y(v)),fill='#d4e0e6',width=2);txt(89,Y(v),str(v),19,ink,'rm')
    for v in ([1,15,30,45,60,75,90] if i<2 else [29,34,39,44,49,54,59]):txt(X(v),top+228,str(v),20,ink,'mm')
    for m,c,w in [('D0',raw,3),('D7',teal,4)]:
        pts=[(X(coord(r)),Y(float(r[m]))) for r in seq];assert all(top<=y<=top+204 for x,y in pts);d.line(pts,fill=c,width=w)
    for (x,y),r in zip(pts,seq):
        if r['D7_state']=='CAUTION':d.ellipse((x-6,y-6,x+6,y+6),fill=alert)
    txt(730,top+253,'评价帧序号' if i<2 else '设备时间（秒，从第一帧评价数据起算）',20,ink,'mm')
img.save(P/'compare.png');Image.open(P/'compare.png').verify()
labels=['原始输出','过去 3 帧中值','固定指数平滑','固定卡尔曼','自适应卡尔曼','尺度与突跳复核','D4 + 尺度与突跳复核','限幅与自适应平滑']
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in line)+'</tr>' for line in rows)+'</tbody></table></div>'
def num(r,k,n=2):return f'{float(r[k]):.{n}f}' if r[k] else '未达到'
main=table('方案|显示帧|平均标准差 mm|最大跳变 mm|>10 mm 次数/帧对|最慢响应差 ms|单步 P95 μs',[[r['method']+' '+labels[i],r['outputs'],num(r,'mean_sd_mm',3),num(r,'max_step_mm'),r['gt10']+'/'+r['pairs'],num(r,'max_delay_ms',0),num(r,'step_p95_us',1)] for i,r in enumerate(S)])
def per(key):
    a,b=M[key,'D0'],M[key,'D7'];return [key,b['n'],num(a,'sd',3),num(b,'sd',3),num(a,'max_step'),num(b,'max_step'),b['caution'],b['eligible']]
static=table('记录|帧数|原始波动 mm|D7 波动 mm|原始最大跳变 mm|D7 最大跳变 mm|存疑|候选', [per(k) for k in ['A01','A02','A03','B01','B02','B03','L30','L40']]);
sim=table('合成场景|方案|最大显示误差 mm|达到90%延迟 ms|疑似冻结帧',[[label,m,num(r,'max_error_when_output'),num(r,'response90_ms'),r['freeze']] for tag,label in [('ramp_fixed','固定框匀速远离'),('slow_fixed','固定框低速远离'),('reverse','往返'),('step_fixed','固定框瞬时远离')] for m in ['D3','D6','D7'] for r in T if r['scenario']==tag and r['method']==m]);
html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V15.5-D 深度稳定与可信度复核</title><style>body{{max-width:1060px;margin:35px auto;padding:0 24px;color:#18344a;font:16px/1.75 'Microsoft YaHei',sans-serif}}h1,h2{{line-height:1.4}}h2{{font-size:21px;margin-top:32px}}b,small{{color:#006b76}}table{{width:100%;font-size:14px;border-collapse:collapse}}td,th{{padding:7px;text-align:right;border-bottom:1px solid #cfdee6;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}th{{background:#eaf2f5}}img{{width:100%;display:block}}.scroll{{overflow:auto}}p,table,img{{break-inside:avoid}}.callout{{background:#f0f6f5;padding:12px 18px}}a{{color:#086c72}}</style>
<small>V15.5-D　/　2026-12-23　/　Aurora S 实机日志 · PC 离线回放</small><h1>距离读数变稳了吗？目标移动时还跟得上吗？</h1>
<p class="callout"><b>建议保留原算法，同时在线记录 D3 和 D7 作为对照，不接管控制。</b> D7 在静止短测中减小了突跳，仍未解决 40 cm 重复摆放读数相差约 19 mm 的问题。D3 在这段前后移动记录中最慢响应差较小，但没有独立的风险标记。两者均未经过本轮在线或水下验证。</p>
<p>数据来自 11 段历史记录，共 13,402 个评价帧。按旧日志给出的追踪框、锁定状态、九点支持数和光轴深度 Z 逐帧回放，不重新检测、追踪或改写原记录。各段独立初始化，滤波不读未来帧。短测用深度窗筛选后的 z_m，早期长测和移动使用 track，均换算为毫米；仅在同一记录内比较。B-02 中止的首次初始化不计入。该批记录参与研发，不是独立盲测。</p>
<h2>1　八种方案比较</h2>{main}
<p>显示帧、波动和跳变仅来自 6 次 × 90 帧短测。波动是每次有值帧的总体标准差再取六次算术平均；跳变只统计相邻两帧均有输出的情况，不能把无输出当作零波动。最慢响应差取下文 9 个阈值事件的最大值。单步计时为本机 Python 单轮回放，不含采集、检测、追踪、画图、编码或网络。</p>
<img alt="两次静止及前后移动的深度对照" src="data:image/png;base64,{base64.b64encode((P/'compare.png').read_bytes()).decode()}">
<h2>2　短时抖动与重新摆放差异</h2>{static}
<p>A、B 分别为 30、40 cm 的三次静止摆放；L30、L40 是另两段约 5 分钟的记录。D7 只在 OUTPUT 时给候选值；INIT（初始化）与 CAUTION（存疑）仅显示，INVALID（失锁或无深度）无值。短测共 540 个显示值、6 帧初始化、7 帧存疑、527 帧候选。候选不等于确认准确，也不是电机指令。L40 的 341 帧存疑要进一步复核，不可直接当成 341 次真实错误。</p>
<p>40 cm 三次中位数极差从 {num(S[0],'spread40_mm')} 变为 {num(S[7],'spread40_mm')} mm。B01 仍有低频变化。外壳参考面与光心偏移尚未确认，无法由此给出绝对精度，不能把平滑当校准。</p>
<h2>3　移动与失锁记录</h2><p>AXIS 共 1,056 帧，D7 显示 1,056 帧，候选 1,047 帧。取 30–41、46–58、69–75.2 秒三段远离、靠近、远离过程，以连续 3 帧达到 330、350、370 mm 方向阈值的第 3 帧为事件，比较对应设备时间戳。9 个事件来自同一条记录，不是 9 次独立实验。D7 显示和候选均命中 9/9；相对原始读数 5 次同帧，最慢晚 200 ms。此处没有外部运动真值，不代表端到端延迟。横移 SIDE 有 844 帧输出；另一次横移 FAIL 在 2,524 帧中只有 123 帧有输入，其余 2,401 帧未输出历史距离。没有修复上游失锁。</p>
<h2>4　已知输入的合成反例（非实机精度）</h2>{sim}
<p>以 14 Hz 合成 300→400 mm，每帧增长 2 mm 或 0.75 mm，或一步跃迁。响应差按到达 390 mm 的首帧计。真值变化 ≥0.5 mm、输出变化 ≤0.1 mm 或缺失记为疑似冻结。D6 在固定框的慢速变化上过度平滑。D7 对 3 个孤立 +40 mm 注入帧均标记存疑，但当两个错误帧连续出现时，显示偏差仍可达 27.14 mm。固定框突然远离时，首帧显示严重滞后；存疑值不能用于控制。</p>
<h2>5　复现和下一步</h2><p>D7 的思路是限制突跳的单次影响，并在近 4–5 帧呈连续趋势、框尺度与深度方向吻合或后续观测确认时缩短平滑时间常数。候选值另设风险检查。若深度丢失，不用旧值冒充当前测量。参数见 stabilizer.py。超过 10 mm 仅为对照指标，不是验收标准。</p><p>下一轮先把纸盒固定在 40 cm 不再重摆，做一次连续采样和多次重启采样，对照 D0、D3、D7，并保存原始图和时间戳。随后用独立标尺和同步视频复测缓慢前后移动，检查变化方向、滞后和误拒绝。未标定前不添加固定补偿。</p>
<p>配套文件：<a href="summary.csv">方案汇总</a> · <a href="metrics.csv">逐段指标</a> · <a href="traces.csv">逐帧结果</a> · <a href="crossings.csv">阈值时刻</a> · <a href="synthetic.csv">合成检查</a> · <a href="sources.csv">原始记录索引</a></p></html>'''
(P/'report.html').write_text(html,'utf-8');print('report saved',P)
