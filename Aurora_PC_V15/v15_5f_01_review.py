"""F-01 verification on saved files only (no camera, no actuator)."""
import csv,json,sys,base64,math,itertools
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from v15_5d.stabilizer import Stabilizer
P=Path(__file__).resolve().parent/'runs'/sys.argv[1]
assert P.name.endswith('_V155F_F01_40cm')
D=P/'analysis';D.mkdir(exist_ok=True)
def read(f):return json.loads((P/f).read_text('utf-8-sig'))
def rows(f):
    with (P/f).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def export(f,data):
    with (D/f).open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
def sane(v):return float(v) if v else np.nan
def save(f,data): (D/f).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.item()),encoding='utf-8')
info=read('F01.json');assert info['complete'] and not info['error'] and info['worker_done'] and info['reader_done']
ses=read('session.json');summary=read('comparison_summary.json');t0=info['start_ts'];t1=info['end_ts'];assert t1-t0>=300_000_000_000
allrows=rows('comparison.csv');frames=rows('frames.csv');assert len(allrows)==ses['counts']['processed']==summary['counts']['frames']
assert [r['ts_ns'] for r in frames]==[r['ts_ns'] for r in allrows]
assert all(int(b['ts_ns'])>int(a['ts_ns']) for a,b in zip(allrows,allrows[1:]))
idx=[i for i,r in enumerate(allrows) if t0<=int(r['ts_ns'])<=t1];R=[allrows[i] for i in idx];F=[frames[i] for i in idx];n=len(R)
ts=np.array([int(r['ts_ns']) for r in R]);t=(ts-t0)/1e9;assert ts[0]==t0 and ts[-1]==t1
methods=['D0','D3','D7'];Z={m:np.array([sane(r[m+'_mm']) for r in R]) for m in methods}
assert all(r['state']==f['state'] and bool(r['D7_candidate_mm'])==(r['D7_state']=='OUTPUT') for r,f in zip(R,F))
assert all(r['D7_state']!='OUTPUT' or float(r['D7_candidate_mm'])==float(r['D7_mm']) for r in R)
assert all((r['state']=='LOCK' and f['valid']=='1') or not any(r[m+'_mm'] for m in methods) for r,f in zip(R,F))
assert np.allclose(Z['D0'],[sane(f['z_m'])*1000 if r['state']=='LOCK' and f['valid']=='1' else np.nan for f,r in zip(F,R)],equal_nan=True)
context=None;cache={};maxerr=0
for r in allrows:
    if context!=r['segment']:
        cache={m:Stabilizer(m) for m in methods};context=r['segment']
    for m in methods:
        result=cache[m].update(int(r['ts_ns'])/1e9,float(r['D0_mm']) if r['D0_mm'] else None,json.loads(r['box']),r['state']=='LOCK',int(r['support'] or 0),context)
        assert bool(r[m+'_mm'])==(result.mm is not None)
        if result.mm is not None:maxerr=max(maxerr,abs(result.mm-float(r[m+'_mm'])))
        if m=='D7':assert result.state==r['D7_state']
assert maxerr<1e-6
raw=np.load(P/'fixed_roi.npz');mapping={int(v):i for i,v in enumerate(raw['ts_ns'])};assert len(mapping)==len(raw['ts_ns'])==ses['counts']['received']
selected=[mapping[v] for v in ts];crop=raw['z_m'][selected];match=raw['ncc'][selected];X,Y,E,B=info['roi']
saved=0;first=None
for r in allrows:
    if not r['raw_file']:continue
    with np.load(P/r['raw_file']) as a:
        u=int(a['ts_ns']);assert u==int(r['ts_ns']);saved+=1
        assert np.array_equal(a['z_m'][Y:B,X:E],raw['z_m'][mapping[u]],equal_nan=True)
        if first is None:first=Image.fromarray(a['rgb']).convert('RGB');first.save(D/'first.png')
assert saved==90
# Verify accepted Z at the original measurement pixels from the SDK crops, before temporal processing.
verified=0
for k,f in enumerate(F):
    if not np.isfinite(Z['D0'][k]):continue
    x,y=int(f['u'])-X,int(f['v'])-Y
    if 2<=x<E-X-2 and 2<=y<B-Y-2:
        d=crop[k,y-2:y+3,x-2:x+3].astype(float);d=d[(d>=.25)&(d<=3)]
        assert len(d) and abs(np.median(d)*1000-Z['D0'][k])<1e-5;verified+=1
seg=np.array([int(r['segment']) for r in R]);validpair=np.r_[False,np.diff(seg)==0];states=Counter(r['D7_state'] for r in R)
steps={};metrics=[];minutes=[];events=[]
for m,z in Z.items():
    step=np.r_[np.nan,np.abs(np.diff(z))];step[~validpair]=np.nan;steps[m]=step
    assert all((v>10)==bool(int(r[m+'_jump'])) for v,r in zip(step[1:],R[1:]))
    def stats(mask):
        values=z[mask];st=step[mask];return dict(method=m,frames=int(mask.sum()),valid=int(np.isfinite(values).sum()),median=np.nanmedian(values),mean=np.nanmean(values),sd=np.nanstd(values),p05=np.nanpercentile(values,5),p95=np.nanpercentile(values,95),pairs=int(np.isfinite(st).sum()),median_step=np.nanmedian(st),p95_step=np.nanpercentile(st,95),max_step=np.nanmax(st),gt10=int((st>10).sum()))
    total=stats(np.ones(n,bool));total['delta_last_first_minute']=np.nanmedian(z[t>=240])-np.nanmedian(z[t<60]);metrics.append(total)
    for i in range(5):
        mask=(t>=i*60)&((t<(i+1)*60) if i<4 else True); minutes.append(dict(minute=i+1,**stats(mask)))
for j in range(n):
    if R[j]['D7_state']!='CAUTION' and not any(steps[m][j]>10 for m in methods):continue
    events.append(dict(frame=j+1,ts_ns=int(ts[j]),sec=t[j],**{m+'_mm':Z[m][j] for m in methods},**{m+'_step_mm':steps[m][j] for m in methods},state=R[j]['D7_state'],reason=R[j]['D7_reason'],box=R[j]['box']))
if events:export('events.csv',events)
export('metrics.csv',metrics);export('minutes.csv',minutes)
tracking=Counter(r['state'] for r in R);zones=Counter(r['zone'] for r in R);gaps=np.diff(t)*1000
risk=np.array([r['D7_state']=='CAUTION' for r in R]);raw_event=steps['D0']>10
report=dict(source=P.name,start=info['wall_start_eval'],end=info['wall_end'],device=info['device'],duration=t[-1],n=n,all_rows=len(allrows),pre_excluded=idx[0],post_excluded=len(allrows)-1-idx[-1],fps=(n-1)/t[-1],arrival_fps=(n-1)/(float(F[-1]['arrival_s'])-float(F[0]['arrival_s'])),processed_gap_max_ms=gaps.max(),processed_gap_over150=int((gaps>150).sum()),tracking=tracking,zones=zones,support=Counter(r['support'] for r in R),same_box=sum(json.loads(r['box'])==info['roi'] for r in R),d7=states,d7_reason=Counter(r['D7_reason'] for r in R),matched_jumps=int((risk&raw_event).sum()),ncc_min=match.min(),replayed_max_delta_mm=maxerr,verified_crops=verified,burst_verified=saved,session_counts=ses['counts'],ref_optical_z=None,nominal_enclosure_mm=400,metrics=metrics)
save('audit.json',report);print(json.dumps(report,ensure_ascii=False,default=lambda v:v.item(),indent=1));print('minute medians',[(r['minute'],round(r['median'],2),r['gt10']) for r in minutes[:5]])
# Low-frequency excursion versus instantaneous changes. Do not smooth before computing metrics.
blocks=[]
for k in range(30):
    mask=(t>=k*10)&((t<k*10+10) if k<29 else True);blocks.append(dict(start_s=k*10,n=int(mask.sum()),**{m:np.nanmedian(zz[mask]) for m,zz in Z.items()}))
export('medians_10s.csv',blocks)
report['block_median_range_mm']={m:float(np.ptp([r[m] for r in blocks])) for m in methods}
peak=int(np.nanargmax(steps['D0']));report['max_event']=dict(frame=peak+1,sec=t[peak],before=Z['D0'][peak-1],after=Z['D0'][peak],at_event={m:steps[m][peak] for m in methods},D7_state=R[peak]['D7_state'])
print('ten-second median spread',report['block_median_range_mm'],'peak',report['max_event']);save('audit.json',report)
img=Image.new('RGB',(1490,1024),'white');d=ImageDraw.Draw(img);ink='#18344a';muted='#476279';colors=['#7b8da2','#c05915','#007960'];red='#b4353f'
def txt(x,y,s,size=23,col=ink,anchor='lm',bold=False):
    d.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',size),fill=col,anchor=anchor)
txt(50,47,'F-01   /   40 cm 固定纸盒 · 五分钟在线测距',34,ink,bold=True)
for k,name in enumerate(['D0 原始','D3 卡尔曼','D7 自适应']):
    xx=850+199*k;d.line((xx,49,xx+42,49),fill=colors[k],width=6);txt(xx+55,48,name,21,colors[k],bold=True)
txt(50,102,f"Aurora S   ·   同一目标、同一设备时间戳   ·   {n:,} 帧   ·   {report['fps']:.2f} FPS   ·   纵轴为光轴深度 Z（mm）",23,muted)

def graph(title,top,lo,hi,mask,k):
    txt(50,top,title,25,ink,bold=True);x0=128;x1=1420;y0=top+47;y1=y0+250
    low=min(np.nanmin(z[mask]) for z in Z.values());high=max(np.nanmax(z[mask]) for z in Z.values());step=max(1,math.ceil((high-low)/5))
    mid=(high+low)*.5;delta=step*3
    Xs=lambda v:x0+(v-lo)/(hi-lo)*(x1-x0);Ys=lambda v:(y0+y1)/2-(v-mid)/delta*125
    for tick in range(-3,4):
        v=mid+step*tick;yy=Ys(v);d.line((x0,yy,x1,yy),fill='#d7e3ec',width=2);txt(x0-14,yy,f'{v:.1f}',18,muted,'rm')
    for v in np.linspace(lo,hi,6):txt(Xs(v),y1+29,f'{v:.1f} s' if k else f'{v:.0f} s',18,muted,'mm')
    for m,col in zip(methods,colors):
        chain=[]
        for j in np.where(mask)[0]:
            if not np.isfinite(Z[m][j]) or (j and not validpair[j]):
                if len(chain)>1:d.line(chain,fill=col,width=3)
                chain=[]
            if np.isfinite(Z[m][j]):chain.append((Xs(t[j]),Ys(Z[m][j])))
        if len(chain)>1:d.line(chain,fill=col,width=3 if k or m!='D0' else 2)
    if k:
        for j in np.where(mask&risk)[0]:
            x=Xs(t[j]);y=Ys(Z['D7'][j]);d.ellipse((x-6,y-6,x+6,y+6),fill=red)
        xx=Xs(t[peak]);d.line((xx,y0-5,xx,y1+5),fill=red,width=2)

graph('全程   /   瞬时跳变减弱不代表慢变化消失',170,0,300,t<=300,0)
lo=max(0,min(295,t[peak]-2.5));graph(f'局部   /   原始最大跳变：第 {peak} → {peak+1} 帧，{steps["D0"][peak]:.2f} mm   ·   红点为 D7 存疑',571,lo,lo+5,(t>=lo)&(t<=lo+5),1)
txt(50,972,'外壳至纸盒正面参考距离 400 mm，未记录光心真值。曲线为实际处理输出，横轴为设备时间。',22,muted)
img.save(D/'depth.png');Image.open(D/'depth.png').verify()
def encoded(name):return 'data:image/png;base64,'+base64.b64encode((D/name).read_bytes()).decode()
def table(headers,data):
    return '<div class="wrap"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in headers.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in data)+'</tbody></table></div>'
fulltable=table('输出|有值帧|中位数|全程标准差|P05～P95|帧间变化 P95|最大跳变|超过 10 mm 次数',[[r['method'],r['valid'],f"{r['median']:.2f}",f"{r['sd']:.2f}",f"{r['p05']:.2f}～{r['p95']:.2f}",f"{r['p95_step']:.2f}",f"{r['max_step']:.2f}",f"{r['gt10']} / {r['pairs']}"] for r in metrics])
mt=table('时间段|帧数|D0 中位数|D3 中位数|D7 中位数|原始跳变 >10 mm|D7 存疑帧',[[f'{k+1} 分钟',minutes[k]['frames'],*[f"{minutes[k+5*i]['median']:.2f}" for i in range(3)],minutes[k]['gt10'],int((risk&(t>=k*60)&((t<(k+1)*60) if k<4 else True)).sum())] for k in range(5)])
tr=table('输出|10 秒中位数极差|末分钟中位数 − 首分钟中位数|标准差相对 D0 降幅',[[m,f"{report['block_median_range_mm'][m]:.2f}",f"{metrics[i]['delta_last_first_minute']:+.2f}",f"{100*(1-metrics[i]['sd']/metrics[0]['sd']):.1f}%"] for i,m in enumerate(methods)])
html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Aurora S | F-01 固定纸盒五分钟在线对照</title><style>body{{max-width:1060px;margin:32px auto;padding:0 22px;font:16px/1.8 'Microsoft YaHei',sans-serif;color:#18344a}}h1,h2{{line-height:1.4}}h2{{font-size:22px;margin-top:36px}}small,b{{color:#007960}}.lead{{background:#edf6f4;padding:14px 20px}}table{{width:100%;font-size:15px;border-collapse:collapse}}th,td{{text-align:right;padding:8px 10px;white-space:nowrap;border-bottom:1px solid #d6e1e7}}th{{background:#edf5f9}}.wrap{{overflow:auto}}img{{max-width:100%;display:block;margin:auto}}a{{color:#00665c}}img,table,p{{break-inside:avoid}}</style>
<small>V15.5-F　/　F-01　/　2026-12-23　/　空气中实机采集与 PC 在线计算</small>
<h1>固定纸盒 40 cm：三路深度连续对照</h1>
<p class="lead">评价段 {t[-1]:.2f} 秒，{n:,} 个处理帧，锁定 {tracking['LOCK']:,} 帧。相邻帧读数变化超过 10 mm 的次数：<b>原始 {metrics[0]['gt10']} 次，D3 {metrics[1]['gt10']} 次，D7 {metrics[2]['gt10']} 次。</b> 请同时查看全程慢变化；平滑不等同于绝对测距精度提升。</p>
<p>用户固定纸盒，外壳前表面至纸盒正面标称 400 mm。Aurora S 固件 2.1.1-rtm，416 × 224 校正图和深度，增强关闭，光流与自适应尺度开启。调用 V15.5-E 工作台实时处理后端，无窗口绘制或运动控制。选区 [208,54,232,76)，宽 24、高 22 像素，经历史纹理和实时预检核对。下图为首个原帧归档的校正图。</p><img src="{encoded('first.png')}" alt="首个存档校正图">
<h2>1　显示距离与帧间跳变（mm）</h2>{fulltable}
<p>D0 是通过局部空间复核的光轴深度 Z，不是空间斜距。D3 为固定卡尔曼滤波，D7 为自适应平滑。标准差以各路有值帧总数为分母。跳变为同一连续段内相邻有效读数差的绝对值，10 mm 仅作本轮对照阈值。D7 统计含初始化和存疑显示值，未剔除不利样本。</p>
<img src="{encoded('depth.png')}" alt="全程及最大原始跳变位置的三路实测曲线">
<p>第 {peak} 至 {peak+1} 帧，原始值 {Z['D0'][peak-1]:.2f} → {Z['D0'][peak]:.2f} mm。同一瞬间 D3、D7 的变化分别为 {steps['D3'][peak]:.2f}、{steps['D7'][peak]:.2f} mm，D7 标记 {R[peak]['D7_state']}。没有同步独立真值，不将存疑次数解释为真错次数。</p>
<h2>2　慢变化和分段统计（mm）</h2>{tr}<p>将全程按设备时间切为 30 个不重叠的 10 秒窗口，取各窗口中位数，再计算最大与最小的差。首末分钟差是有符号变化量，不代表线性漂移。分钟交界处的跳变计入后一个时段。</p>{mt}
<h2>3　可信度、数据完整性与边界</h2>
<p>D7 候选 {states['OUTPUT']} 帧，存疑 {states['CAUTION']} 帧，初始化 {states['INIT']} 帧，无效 {states['INVALID']} 帧。{report['matched_jumps']} 次原始超过 10 mm 的跳变当帧被标为存疑。存疑时保留显示，但不提供候选值；本轮无任何电机输出。</p>
<p>设备时间处理速率 {report['fps']:.2f} FPS；PC 到达时间计算 {report['arrival_fps']:.2f} FPS。处理时间戳最大间隔 {report['processed_gap_max_ms']:.2f} ms，超过 150 ms 的间隔 {report['processed_gap_over150']} 次。会话共接收 {report['session_counts']['received']} 帧，处理 {report['all_rows']} 帧，应用层覆盖未处理 {report['session_counts'].get('skipped',0)} 帧。排除锁定前 {report['pre_excluded']} 帧、结束后 {report['post_excluded']} 帧。接收端的计数不能证明传感器或网络完全无丢帧。</p>
<p>主日志和三路日志时间戳逐行一致；90 对校正图及完整 SDK 深度已复核，另保存全程固定选区的灰度与深度。由局部原始深度验证 {verified} 帧测点，三路回放与在线结果最大差 {maxerr:.2g} mm。以上为软件一致性复核，不等于光心标定。原始追踪框与初始位置完全一致 {report['same_box']} 帧。下一步建议保持原位，分次仅重连 SDK，比较启动阶段与稳态的变化。</p>
<p>评价起点：{info['wall_start_eval']}。会话：{P.name}。<a href="metrics.csv">三路汇总</a> · <a href="minutes.csv">逐分钟</a> · <a href="medians_10s.csv">十秒窗口</a> · <a href="events.csv">事件</a> · <a href="audit.json">复核</a> · <a href="../comparison.csv">原始对照日志</a></p></html>'''
# Re-entry jumps: do not confuse adjacent display samples with successive eligible outputs.
jumps7=np.flatnonzero(steps['D7']>10)
contexts=[dict(frame=k+1,**R[k]) for j in jumps7 for k in range(max(0,j-2),min(n,j+2))]
if contexts:export('D7_jump_context.csv',contexts)
candidates=[i for i,r in enumerate(R) if r['D7_candidate_mm']]
reentry=[]
for a,b in zip(candidates,candidates[1:]):
    change=abs(Z['D7'][b]-Z['D7'][a]);
    if change>10:reentry.append(dict(start_frame=a+1,end_frame=b+1,skipped=b-a-1,elapsed_ms=(t[b]-t[a])*1000,delta_mm=change))
if reentry:export('candidate_changes.csv',reentry)
post=sum(R[j-1]['D7_state']=='CAUTION' and R[j]['D7_state']=='OUTPUT' for j in jumps7)
report['D7_reentry']=dict(display_jumps_after_caution=post,successive_candidate_changes_over10=reentry);save('audit.json',report)
text=f"<h2>4　恢复输出时的变化</h2><p>D7 显示曲线有 {len(jumps7)} 次相邻变化超过 10 mm，其中 {post} 次发生在存疑后恢复候选的第一帧。将存疑和初始化帧排除，按先后顺序比较相继两次可用候选（允许中间有空缺），共有 {len(reentry)} 次变化超过 10 mm，最大 {max((r['delta_mm'] for r in reentry),default=0):.2f} mm。这和连续显示帧是不同统计口径，不能相加。后续应专项验证恢复瞬间的输出变化，在真实位移对照前不要直接控制机器人。</p>"
html=html.replace('<p>评价起点：',text+'<p>评价起点：');print(report['D7_reentry'])
(D/'report.html').write_text(html,encoding='utf8');print('saved',D)
