from replay import *
from collections import Counter
import ast,re


def table(head,records):
    return '<div><table><tr>'+''.join('<th>'+h+'</th>' for h in head.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in line)+'</tr>' for line in records)+'</table></div>'

def total(rr,field):return sum(int(r[field]) for r in rr)
def csv17(name):return rows(OUT/(name+'.csv'))
def point(r):return r['variant']=='click' or r['variant'].startswith('point_')
def subset(rr,**keys):return [r for r in rr if all(r[k]==val for k,val in keys.items())]

def main():
    assert digest()=={r['file']:r['sha256'] for r in csv17('versions')}
    rr=csv17('results');f=subset(rr,batch='F');bb=subset(rr,variant='box');cc=subset(rr,variant='click')
    assert len(rr)==348 and len(bb)==len(cc)==54 and total(bb,'n')==18604
    assert not subset(bb,status='INVALID') and len(subset(cc,status='INVALID'))==3
    valid=[q for q in rr if q['status']!='INVALID'];assert not any(int(q['risk']) for q in valid)
    old=subset(rows(BASE/'main.csv'),method='V15.16');oldstress=subset(rows(BASE/'stress.csv'),method='V15.16')
    points=[r for r in f if point(r)];assert len(points)==108 and len(subset(points,status='INVALID'))==3
    assert all(len({r['selected'] for r in subset(f,key=k) if r['status']!='INVALID'})==1 for k in data.CASES)
    stress=[r for r in f if not point(r) and r['variant']!='box' and r['key'] in TARGET];assert len(stress)==48
    paired=[];summary=[]
    for k in TARGET:
        a=subset(stress,key=k);before={r['variant']:r for r in subset(oldstress,key=k)}
        same=[r for r in a if before[r['variant']]['status']!='INVALID'];assert all(r['locked']==r['action_n'] for r in a)
        ns=sum(int(before[r['variant']]['locked']) for r in same);n=total(same,'action_n');paired.extend(same)
        summary.append([k,len(same),f'{ns}/{n}（{ns/n:.2%}）',f'{n}/{n}',sum(before[r['variant']]['locked']==r['action_n'] for r in same),len(same)])
    assert len(paired)==46 and total(paired,'action_n')==7740
    assert sum(int(q['locked'] or 0) for q in oldstress if q['key'] in TARGET)==6652
    assert all(r['status']=='ABSENT' for r in subset(f,key='F09'))
    assert all(r['status']=='CONTINUOUS' for r in subset(f,key='F08'))
    ctr=[r for r in csv17('controls') if r['method']=='V15.17' and r['condition']!='same'];assert len(ctr)==36 and not total(ctr,'distance')
    assert len(data.read(OUT/'gui.json'))==8
    html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>V15.17｜同一物体，不同选法</title><style>
body{max-width:1080px;margin:36px auto;padding:0 4%;background:#f4f8fa;color:#153446;font:16px/1.8 'Microsoft YaHei',sans-serif}h1,h2,h3{line-height:1.4}h2{margin-top:2em;border-top:1px solid #c4d6dc;padding-top:18px}a,small,b{color:#006a61}a{display:inline-block;margin-right:16px}aside{background:#e1f3ed;border-left:5px solid #138471;padding:16px 20px}.warn{background:#fff1d4;border-color:#e49a28}img,video{display:block;width:100%;margin:14px 0}video{background:#102837}div{overflow:auto}table{white-space:nowrap;border-collapse:collapse;width:100%;font-size:15px;background:white;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:7px 10px;border-bottom:1px solid #d8e3e9}th{background:#15394d;color:white}summary{cursor:pointer}</style>
<small>AURORA S　/　V15.17　/　PC 离线算法评审</small><h1>同一个物体，点在不同位置还能跟住吗？</h1>
<aside>对 F 系列 12 段录像，每段在原人工框中心及周边 8 个位置模拟点击。108 个请求中 105 个通过预检，且同一段内通过的点都选中了相同区域。另 3 个点没有有效深度，系统要求重新选择。该比例是点选受理率，不是身份准确率。</aside>
<img src="clicks.png" alt="四组真实初始帧及模拟九点分布"><p>上图为原始初选帧局部放大。每段九个点来自人工框中心横纵各偏移 −4、0、+4 像素，可用于检查点选位置敏感性，不能代表不同操作者的实际行为。F06 右侧三个点被拒绝；粗框仍可利用周围有效深度。</p>
<h2>01　从人工粗框到稳定特征区</h2><p>先在点击位置或手画框中心查找深度相近、彼此相连的物体表面。按其中心和尺寸建立标准区、紧凑区和外围区，最多三种。对有较大前景覆盖的手动小框尽量保留原意。前 10 帧检查外观、有效深度、位置漂移及深度波动；不稳定时最多检查 20 帧，仍不满足就要求重选。预检期间不输出可用距离，确认后固定模板，不回看未来帧。</p>
<p>V15.17 只改变初始化，跟踪和遮挡恢复仍由 V15.16 负责。54 个原框中 29 个保留手动输入路径，25 个走自动处理。F 系列预检用 10 或 16 帧，约 0.60 至 1.07 秒的录像时间，不是实机端到端延迟。</p>
<h2>02　同一段录像，改变手画框</h2><p>F04、F06、F07、F11 分别向四个方向偏移、各边向内缩或向外扩 2 和 4 像素，每段 12 种。V15.16 无法初始化的 F06 右移 2、4 像素两组单列，不把缺测当成零帧。以下只对比两版都能初始化的 46 组。</p>"""
    html+=table('录像|可配对数|V15.16 锁定帧|V15.17 锁定帧|旧版全程锁定组|新版全程锁定组',summary+[['合计',46,'6,652/7,740（85.94%）','7,740/7,740',26,46]])
    html+="""<p>另外两组 V15.17 均为 168/168。48 个输入都获准且操作窗无中断，但仅对应 4 条录像。相同录像中得到完全相同前景、输入路径及候选集合的请求共用一次后续计算；不能当成 48 次新实物实验。四段使用原始框时两版均锁定 673/673，稳定距离候选均为 616/673。</p>
<h2>03　四段原始录像同步慢放</h2><p>选取旧版表现较差的扰动案例。两版输入一致，表中按完整操作窗统计；视频仅显示关键帧段，约 1/3 速。不是人工逐帧身份裁决。</p>"""
    for a,title in zip(csv17('clips'),['上下移动 · 框上移 2 像素','前后往返 · 各边内缩 2 像素','转动 · 框右移 4 像素','接近边界 · 框下移 4 像素']):
        k=a['key'];html+=f"<h3>{k}　{title}　{a['before']} → {a['after']} 帧锁定</h3><video controls muted preload='none' src='{k}.mp4' poster='{k}.png'></video><a href='{k}.mp4'>播放第 {a['first']}–{a['last']} 帧</a><a href='{k}.png'>比较截图</a>"
    html+="""<h2>04　54 段完整录像的回归结果</h2><p>全部 18,604 帧来自已有实物录像。用原框和以原框中心代替用户点击两种方式分别测试。不同实验组分别统计，不以暂停帧计算身份准确率。下表“持续恢复”要求发生过恢复，且此后不再中断。</p>"""
    comp=[]
    for tag,sub in [('V15.16 原框',old),('V15.17 原框',bb),('V15.17 模拟中心点击',cc)]:
        ret=subset(sub,group='return');neg=subset(sub,group='negative');motion=subset(sub,group='motion')
        comp.append([tag,54-len(subset(sub,status='INVALID')),len(subset(motion,status='NO_LOSS')),sum(q['status'] in ('BREAK','CONTINUOUS') for q in ret),len(subset(ret,status='CONTINUOUS')),len(subset(neg,status='ABSENT')),sum(float(q['post_search_s'] or 0)>=3 for q in neg)])
    html+=table('输入|受理 /54|提示后无失锁 /14|曾恢复 /25|持续恢复 /25|未再接管 /15|有效搜索 ≥3s',comp)
    html+="""<aside class=warn>自动点选尚不能完全代替手画框。A2-C01、A2-C02 因深度区域边界不可靠被拒绝，A1-C05 未通过预检。D02、D04 使用中心点后，原来恢复后持续锁定变为再次中断。点选模式下 14 段已受理负样本无再接管，另 1 段未受理，不计作安全拒绝成功。</aside>
<p>F08 在第 97 帧重新锁定，确认后 85/85；F09 确认后 213 帧无重新锁定、无可用距离，其中实际搜索约 7.27 秒。另做 36 组替换、无深度、距离冲突、空场、相邻复制和无深度复制测试，均无距离候选；其中 6 组仍有短时纯图像锁定。这里只验证软件行为，未验证真实双目标的身份正确性。</p>
<h2>05　分阶段跟随：特征框变小会影响触边时机</h2><p>同时记录绿色特征框和按初选深度区域投影的估计外廓（不小于特征框）。两条路径均独立运行 44% / 82% 双警戒框，只作观察。估计外廓不是逐帧测得的真实边缘。</p>"""
    arows=[]
    for k in data.CASES:
        u=subset(old,key=k)[0];r=subset(bb,key=k)[0];a=ast.literal_eval(u['zones']);arows.append([k,u['usable']+' → '+r['usable'],r['action_n'],r['steps'],a.get('STRONG',0),r['strong'],r['extent_strong']])
    html+=table('录像|D7 候选帧 旧→新|操作窗帧数|预检帧|旧框强跟随|特征框强跟随|外廓强跟随',arows)
    html+="""<p>F04、F05、F10 的旧框分别触发强跟随 22、117、96 帧，新版两种范围均为 0。可能涉及旧框包含背景或新外廓偏小。没有独立轮廓真值，不能把减少触发解释成优化；待专门触边测试后再决定采用哪种范围。F12 距离候选由 143 降至 137，也需复测。</p>
<h2>06　有效性边界</h2><p>仅对 F 系列 10 段非遮挡操作窗，直接选首个标准候选为 1,934/1,939 帧，取初始质量最高候选和完整预检均为 1,939/1,939 帧。当前证据支持标准化选区，尚未证明预检能在静态评分之上提升锁定率。</p><p>三段未完成确认的中止录像不加入正式统计。F07 为 27/169 → 27/169；F11 两段分别为 38/169 → 100/169、21/170 → 33/170。说明较大旋转与越界仍需新样本。下一步优先比较中心点击与保留外围纹理的遮挡恢复，再独立验证出画风险。</p><h2>下载复算记录</h2>"""
    for name,caption in [('results','选框与点选结果'),('frames','逐帧输出'),('options','候选排名'),('controls','异常输入'),('ablation','候选消融'),('excluded_diagnostic','中止记录'),('checks','初始化自检'),('clips','视频索引'),('sources','原始目录'),('versions','版本')]:html+=f"<a href='{name}.csv'>{caption}</a>"
    html+="<a href='../v15_16/report.html'>V15.16 对照</a></html>"
    for path in re.findall("(?:src|href|poster)='([^']+)'",html):assert (OUT/path).is_file(),path
    (OUT/'report.html').write_text(html,encoding='utf8');print('PASS',summary,comp)
if __name__=='__main__':main()
