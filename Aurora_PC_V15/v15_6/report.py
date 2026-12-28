from evaluate import *
from PIL import Image,ImageDraw,ImageFont
import base64

def rows(name):return csvread(OUT/(name+'.csv'))
font=lambda size:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
ink='#163554';teal='#007260';orange='#af441e';blue='#186baf'
def text(x,y,s,size=21,col=ink,a='lm'):d.text((x,y),s,font=font(size),fill=col,anchor=a)
def image(name):
    dest=OUT/(name+'.png');img.save(dest);Image.open(dest).verify()
    return '<img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode(dest.read_bytes()).decode()+'">'

def table(head,items):return '<div><table><tr>'+''.join('<th>'+k+'</th>' for k in head.split('|'))+'</tr>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in items)+'</table></div>'
a=read(OUT/'cores.json');src=rows('sources');f06=rows('F06_comparison');f02=rows('F02_fixed_crop');stress=rows('stress');fm=rows('movement');sm=rows('scale_movement');timing=read(OUT/'timing.json');ui=read(OUT/'gui_test.json');assert len(variants)==9 and len(stress)==18*len(variants) and len(f06)==8*(len(variants)+2) and set(r['method'] for r in stress)==set(variants) and sum(int(x['n']) for x in src)==888
img=Image.new('RGB',(1340,480),'white');d=ImageDraw.Draw(img);text(35,43,'F-06   /   在原选框内自动找出互不重叠的纹理块',31);text(35,87,'黄色：用户原选框      青色：用于投票的局部模板      仅用各段首帧图像及深度选取，未输入纸盒模板。',22,teal)
for j,i in enumerate([2,4,5,7]):
    rec=src[i-1];case=rec['case'];info=a[case];x=38+326*j;y=131
    with np.load(ROOT/rec['path']) as data:im=data['rgb'][0]
    crop=Image.fromarray(im[36:102,183:255]).resize((288,264),Image.Resampling.NEAREST);img.paste(crop,(x,y))
    def box(u,v,r,b,color):d.rectangle((x+(u-183)*4,y+(v-36)*4,x+(r-183)*4-1,y+(b-36)*4-1),outline=color,width=3)
    box(*info['roi'],'#ffc344')
    for u,v,k,_ in info['cores']:box(u,v,u+k,v+k,'#00ffcf')
    text(x+144,432,f"{case}   /   {len(info['cores'])} 个核心区",21,ink,'mm')
cores=image('core_selection')
img=Image.new('RGB',(1390,602),'white');d=ImageDraw.Draw(img);text(40,42,'F-02  人工遮挡   /   同一段固定选区，改变搜索时限',30);text(40,86,'局部灰度图放大，时间来自设备时间戳。图中没有原选区外的画面。',22,ink)
log=rows('F02_timeline');ts0=read(F02/'F02.json')['start_ts'];orig=csvread(F02/'frames.csv');old=np.array([(int(r['ts_ns'])-ts0)/1e9 for r in orig]);ann=read(ROOT/'results/v15_5f/F06/F02_1_annotation.json')
with np.load(F02/'fixed_roi.npz') as raw:
    ts=(raw['ts_ns']-ts0)*1e-9
    for j,sec in enumerate([19.6,20.6,21.93,22.2,22.47,23.]):
        idx=int(np.argmin(abs(ts-sec)));x=45+222*j;crop=Image.fromarray(raw['gray'][idx]).resize((192,176),Image.Resampling.NEAREST);img.paste(crop,(x,120));text(x+96,322,f'{ts[idx]:.2f} 秒',21,ink,'mm')
colors={'LOCK':teal,'RESELECT':orange,'SEARCH':'#ce9240','CONFIRM':blue}
for j,(name,label) in enumerate([('old','原实机记录'),('scale_2s','新版固定 2 秒'),('scale','新版动态时限')]):
    seq=[(t,r['state']) for t,r in zip(old,orig)] if name=='old' else [(float(r['t']),r['state']) for r in log if r['method']==name]
    y=373+j*53;text(36,y+16,label);X=lambda t:215+max(0,min(4,t-19.5))*279
    for (t,s),(t2,_) in zip(seq,seq[1:]):
        if 19.5<t2 and t<23.5:d.rectangle((X(t),y,X(t2),y+30),fill=colors[s])
for s in range(5):text(X(19.5+s),545,str(19.5+s)+' s',17,ink,'mm')
for j,(s,n) in enumerate(zip(colors,['锁定','等待重选','搜索','确认'])):text(340+220*j,580,'■  '+n,20,colors[s])
timeline=image('F02_timeline')
assert next(r for r in f02 if r['variant']=='scale_2s')['post_lock']=='0'
short=[]
for tag,name in [('legacy_user','旧版＋原选框'),('legacy_small','旧版＋已知小框'),('full','多区固定尺寸'),('scale','多区多尺度')]:
    selected=[r for r in f06 if r['method']==tag and r['eligible']=='True'];assert len(selected)==4
    short.append([name,sum(r['outcome']=='recovered' for r in selected),sum(r['outcome']=='kept' for r in selected),f"{st:.1f}" if (st:=statistics.mean(float(r['confirm_ms']) for r in selected)) else '-',f"{statistics.mean(float(r['depth_confirm_ms']) for r in selected):.1f}",sum(int(r['low_texture_outputs']) for r in selected),sum(int(r['post_aligned']) for r in selected)])
print(short)
def stval(case,method,key):return next(r[key] for r in stress if r['case']==case and r['method']==method)
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V15.6 纸盒遮挡与身份恢复</title><style>body{margin:38px auto;max-width:1020px;padding:0 22px;color:#193853;font:16px/1.78 'Microsoft YaHei',sans-serif}strong,small,a{color:#006960}h1,h2{line-height:1.3}h2{margin-top:38px;font-size:22px}div{overflow:auto}th,td{padding:9px 12px;white-space:nowrap;text-align:right;border-bottom:1px solid #dce7e8}th{background:#edf5f5}td:first-child,th:first-child{text-align:left}table{border-collapse:collapse;width:100%;font-size:14px}img{width:100%}p,table,img{break-inside:avoid}.note{background:#edf5f4;padding:14px 18px}.warn{color:#a13814}</style><small>V15.6　/　2026-12-23 采集　/　Aurora S 历史记录 · PC 回放与合成对照</small><h1>纸盒被遮住后，能否再找回同一目标？</h1><p class="note"><strong>建议与旧版并行记录，不切换默认追踪器。</strong> 延长稳定目标的搜索时间让一个既有失败样本在原位置恢复；多尺度模板弥补了固定尺寸版本在前后移动时丢框的问题。短遮挡没有证明新版更快，同外观同深度的替身仍会误锁。</p>
<h2>1　已确认人工遮挡的 F-02：能等到目标重新出现吗？</h2>'''+timeline+'''<p>旧版实机在 19.93 秒进入搜索，21.93 秒要求重选。约 22.20 秒开始，原选区纹理再次连续三帧相似。新版多尺度回放在 22.27 秒重新输出框，22.47 秒完成连续三帧输出复核，之后到结束保持锁定。相同新版只改为固定 2 秒就未恢复。此结果支持延长搜索时间，不证明每个新增模块都有效。</p><p class="warn">该段只有 24×22 固定裁剪。不能检验跨位置搜索或邻近替身。新版首次停止输出框在 20.27 秒，比旧版晚约 0.33 秒，旧版开始搜索至外观重现期间仍有 4 帧报锁定，不能称为全程正确。</p>
<h2>2　F-06：在大框内自动提取纹理</h2>'''+cores+'''<p>在选框内按有效深度、局部对比度和边缘分布选取 3～4 块互不重叠的区域，分布不足时缩小模板，仍不足则拒绝初始化。用相对位置投票、候选分差、光轴深度一致性和连续三帧判定尝试恢复。模板冻结不更新。历史稳定时最多搜索 6 秒，其余情况 2 或 3.5 秒，最大搜索范围每轴 64 像素。</p>'''
html+=table('算法|中断后恢复|未判失锁|确认均值 ms|深度候选均值 ms|低相似时有框帧|重现后对齐帧 / 300',short)
html+='''<p>8 段共 888 帧，8 帧用于初始化。沿用上一轮事后挑出的 T02、T04、T05、T07 时窗；其余两段起始不稳，两段没有可靠时窗。全部原始在线判定仍为 REVIEW。评分窗口先前来自小框结果，对旧版小框可能有利。时间按 PC 收帧时间，从固定小框纹理恢复开始，至连续 3 帧锁定且与对应初始框重叠比 ≥0.60、参考区相关系数 ≥0.90；深度另需连续有 D7 候选。未失锁样本也按重现后连续 3 帧计时。多区深度为各块按初始位置差修正的中位数，旧版为九点复核后的实测像素，不据此比较测距精度。</p>'''
html+='<h2>3　移动记录：输出覆盖，不代表跟对</h2>'+table('历史场景|评价帧|旧版有框|固定尺寸有框|多尺度有框|多尺度与旧框重叠比≥0.60',[[name,r['n'],r['legacy'],r['v156'],s['v156'],s['aligned']] for name,r,s in zip(['长横移','短横移','前后移动'],fm,sm)])
html+=f'''<p>对齐口径：第一帧按原选框初始化，使用记录中的同戳图像与深度，旧版列来自实机日志。长横移两版均未解决长期丢失。前后移动中固定尺寸版本在约 42.93 秒后进入重选，多尺度版本恢复到旧版输出覆盖。PC 回放中多尺度更新耗时中位 {timing['scale_median_ms']:.2f} ms，P95 为 {timing['scale_p95_ms']:.2f} ms（880 帧，不含初始化、图像转换、UI、D7 和输入），不是设备实时性能。</p>'''
html+='<h2>4　合成反例与单项消融</h2>'+table('构造场景|对照设置|对照误锁帧|固定尺寸完整版|多尺度版',[[name,ab,stval(case,m,'false_lock'),stval(case,'full','false_lock'),stval(case,'scale','false_lock')] for case,m,name,ab in [('clone_far','no_z_gate','相同纹理但远 17 cm','关闭深度检查'),('two_tied','no_rival','两个等强替身','关闭竞争拒绝'),('brief_clone','one_frame','替身只出现两帧','单帧确认'),('clone_same','full','同位置同纹理同深度替换','固定尺寸')]])
html+=f'''<p>取一块真实纹理，在人工背景中按 14 Hz 平移、复制、遮盖或改变深度。18 种情形、9 个版本，每例 154 个评价帧，均为确定性反例而非独立随机试验。误锁指无目标仍有框或与真值重叠比不足 0.6。深度、竞争和单帧消融应与固定尺寸完整版比较；多尺度列另列。双候选、短替身和远替身均未诱发多尺度版误锁；同位置、同图案、同深度的单个替身造成 114 帧误锁。遮挡首选模板一处时，重叠模板正确输出 {stval('weak_core','overlap','correct')}/154，分离模板 {stval('weak_core','full','correct')}/154。目标不回来时维持暂停。3 秒和 4 秒后平移返回能恢复，7 秒超时；不能把这个结果写成实物通过。</p>
<h2>5　下一步验证</h2><p>独立入口 08 使用旧版绿框、新版蓝框；同一时间戳另记 v156_shadow.csv，不接管控制。3 秒模拟界面试验中旧版终态 {ui['legacy']}，新版终态 {ui['v156']}。下一次取未见过的 1、2、3 秒实物遮挡，另测原目标不回来、相同包装替身与深度缺失。用外部标记或独立视角核对身份；不可只按有框率或重现相似度验收。</p>
<p><a href="sources.csv">源记录与窗口</a> · <a href="F02_fixed_crop.csv">固定裁剪</a> · <a href="F06_comparison.csv">短遮挡</a> · <a href="scale_movement.csv">移动</a> · <a href="stress.csv">合成对照</a> · <a href="gui_test.json">模拟 GUI</a></p></html>'''
(OUT/'report.html').write_text(html,encoding='utf8');print('Report ready:',OUT)
