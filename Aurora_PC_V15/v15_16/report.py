from data import *
from v15_16.evaluate import OLD,NEW,TARGETS,hashes
from v15_16.review import readcsv
from collections import Counter
import re


def table(head,rows):
    return '<div><table><tr>'+''.join('<th>'+a+'</th>' for a in head.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+str(a)+'</td>' for a in r)+'</tr>' for r in rows)+'</table></div>'

def sub(rr,**kw):return [r for r in rr if all(r[k]==v for k,v in kw.items())]
def total(rr,k):return sum(int(r[k]) for r in rr)

def main():
    assert {r['file']:r['sha256'] for r in readcsv('versions')}==hashes()
    trials=readcsv('main');stress=readcsv('stress');gaps=readcsv('gaps');ctrl=readcsv('controls');extra=readcsv('excluded_diagnostic');lat=readcsv('latency')
    new=sub(trials,method=NEW);assert len(new)==54 and total(new,'n')==18604
    assert {q['key'] for q in new if int(q['changed'])}==set(TARGETS)
    assert len(gaps)==6 and total(gaps,'new_lock')==total(gaps,'frames')==86
    assert len(stress)==144 and len(ctrl)==84 and len(lat)==18956
    neg=sub(new,group='negative');assert len(neg)==15 and not total(neg,'after_loss_lock') and not total(neg,'after_loss_can')
    abnormal=[q for q in ctrl if q['condition']!='same' and q['method']==NEW];assert len(abnormal)==36 and total(abnormal,'distance')==0
    assert all(q['condition']=='noZ' or int(q['lock'])==0 for q in abnormal)
    html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>V15.16｜低速跟踪连续性实验</title><style>
body{margin:36px auto;max-width:1060px;padding:0 4%;font:16px/1.8 'Microsoft YaHei',sans-serif;background:#f4f8f9;color:#143447}h1,h2,h3{line-height:1.4}h2{margin-top:2em;border-top:1px solid #b9cdd4;padding-top:18px}b,a,small{color:#00685e}a{margin-right:16px;display:inline-block}div{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;background:white;font-variant-numeric:tabular-nums}th,td{padding:8px 10px;text-align:left;border-bottom:1px solid #dbe5e6}th{background:#13384d;color:white}aside{background:#dff2ee;border-left:5px solid #148379;padding:14px 20px}.caution{background:#fff4db;border-color:#e5a53c}video{width:100%;height:auto;display:block;background:#0b2131;margin:14px 0}summary{cursor:pointer}small{letter-spacing:1px}</style>
<small>AURORA S　/　V15.16　/　PC 离线候选 · 无设备连接，无控制输出</small>
<h1>一次短暂的匹配失败，会引起多长的追踪中断？</h1>
<aside>同一批 4 段实拍，使用原始人工框时，旧版 6 段中断、86 帧暂停，新版 0 段中断。改变初始框后，只有 26/46 组可运行测试全程锁定。当前证据支持保留候选版继续验证，不足以替换正式工作台。</aside>
<h2>01　原始选框对照</h2><p>选择 2026 年 12 月 26 日的 F04、F06、F07、F11 作为开发样本。对照为 V15.15 工作台中运行的 V15.14 算法。双方使用相同的初选帧、图像、深度、时间戳和 D7 稳定器。仅统计 ACTION 操作窗。</p>"""
    names=['上下移动','偏框往返','缓慢转动','接近边界'];rows=[]
    for key,label in zip(TARGETS,names):
        a,b=sub(trials,key=key);n=a['action_n'];assert n==b['action_n']
        rows.append([key+' '+label,a['locked']+'/'+n,b['locked']+'/'+n,a['gaps']+' → '+b['gaps'],a['usable']+' → '+b['usable'],b['action_bridges']])
    for k,tag in enumerate((OLD,NEW)):
        rr=[r for r in trials if r['method']==tag and r['key'] in TARGETS];assert [total(rr,v) for v in ('action_n','locked','usable','gaps')]==[[673,587,533,6],[673,673,616,0]][k]
    html+=table('场景|旧版锁定|新版锁定|中断次数|可用距离帧|新增接续帧',rows+[['四段合计','587/673','673/673','6 → 0','533 → 616','18']])
    html+="""<p>接续只在原有路径无法正常匹配时介入，18 帧接续使后续帧不必重新搜索或等待确认。新版仍有 57 帧未输出稳定距离；锁定不等于身份正确，更不等于云台已经响应。F04 新增 22 帧强跟随判定，F06 变为全窗弱跟随，F11 仍未触发强跟随，应另测实际越界与回中。</p>
<h2>02　四段关键回放</h2><p>从原始 BGR 记录同位置裁剪并放大。左侧为复算并核对过的在线基准，右侧为离线候选版。蓝色表示新接续实际发生的帧，绿色表示原有追踪路径。</p>"""
    remarks=['原版第 86 帧与第 183 帧未通过外观匹配。V15.16 用上一帧确认局部平移，再用初始图案和当前深度核对。两次接续避免进入搜索。','原版两次出现深度冲突。新版在第 124 帧发现原候选仍有两处一致深度，且独立的前景局部测量通过至少三票，位置和尺度也相符。不是沿用上一帧距离。','转动时，物体的投影宽高不再同步变化。只允许等比缩放时锁定 158/169 帧；允许不同宽高后为 169/169 帧。这里验证的是外观适配，不是三维姿态解算。','原版第 175–181 帧暂停。新版保持锁定，但全窗仍有 2 帧仅图像锁定，未通过强跟随触发验证。']
    for k,title,text in zip(TARGETS,names,remarks):
        html+=f'<h3>{k}　{title}</h3><video controls muted preload="none" src="{k}.mp4" poster="{k}.png"></video><a href="{k}.mp4">打开慢放</a><a href="{k}.png">查看首个中断帧</a><p>{text}</p>'
    html+=table('录像|旧版中断帧|恢复帧|间隔 / s|保留光流点|中心差中位 / px|最大差 / px',[(r['case'],r['start']+'–'+r['last'],r['restored'],r['seconds'],r['flow_points'],r['median_px'],r['max_px']) for r in gaps])
    html+="""<p>间隔从首个未锁定帧算至恢复帧，区别于上轮首末未锁定帧差。用中断前的有效前景特征点单独计算双向光流，未向算法反馈。6 段的中心差最大 1.76 像素，这是同源运动一致性检查，不是标注误差或物理测距精度。</p>
<h2>03　改变人工选框后会怎样？</h2><p>每段在上、下、左、右、各边内缩和外扩 6 个方向分别改变 2 或 4 像素。两版都拒绝了 F06 右移 2 和 4 像素的初始化（选框中心缺少有效深度），不记作成功，不填入逐帧分母。</p>"""
    items=[]
    for k in [*TARGETS,'合计']:
        tmp=[k]
        for tag in (OLD,NEW):
            rr=[r for r in stress if r['key'] in TARGETS and k in (r['key'],'合计') and r['method']==tag and r['status']!='INVALID']
            n=total(rr,'action_n');lock=total(rr,'locked');tmp+=[f'{lock}/{n}（{lock/n:.2%}）',str(sum(r['locked']==r['action_n'] for r in rr))+'/'+str(len(rr))]
        items.append(tmp)
    html+=table('录像|旧版锁定|旧版无中断|新版锁定|新版无中断',items)
    html+="""<aside class=caution>46 组可比较的动作窗里，20 组仍有中断。F04 上、下偏移 2 像素都只有 38/168 帧锁定；F11 下移 4 像素为 62/168。重复回放不是独立样本。建议把低覆盖或不稳的框显式提示为需重选，避免把原始框表现外推至任意选框。</aside>
<h2>04　安全回归与反例</h2><p>历史 42 段加本轮 12 段，合计 54 段、18,604 帧。除四段开发样本，其余 50 段的状态、原因、框、深度、D7 候选与分级均无变化。25 次原物返回有 21 次恢复后未再中断。15 段移除或替换均未在首次失锁后再锁定或输出距离候选，其中 12 段确认后有效搜索至少 3 秒。F09 确认后 213 帧包含终止重选状态，实际有效搜索跨度约 7.27 秒。F08 与 F09 各 12 种选框变化分别维持连续恢复和拒绝。</p>
<p>在六个中断起点分别重复 12 帧构造输入，测试替代物、无深度、远距离冲突、空场、相邻复制物和复制物无深度共 36 组。早期版本允许部分重复目标再接管。修正后这些条件均无新增接续及距离输出。无深度时两组仍有短时图像锁定。这个测试不是实拍双目标，也不能证明可区分所有同款物体。</p>
<h3>中止记录另列，未计入以上结果</h3>"""
    html+=table('中止记录|旧版操作窗|新版操作窗|新版接续帧',[(a['trial'],a['locked']+'/'+a['action_n'],b['locked']+'/'+b['action_n'],b['bridges']) for a,b in zip(extra[::2],extra[1::2])])
    html+="""<p>三段都未完成操作确认。可见动作窗的表现均未改善，不能作为验收成功或失败的正式分母，但提示旋转、边界条件仍有风险。</p>
<h2>05　算法开销与验证边界</h2>"""
    perf=[]
    for tag in [OLD,NEW]:
        x=np.array([float(q['ms']) for q in sub(lat,method=tag)]);perf.append([tag,len(x),*[f'{v:.2f}' for v in np.percentile(x,[50,95,99,100])],int(sum(x>50))])
    html+=table('版本|帧次|中位 ms|P95 ms|P99 ms|最大 ms|超过 50 ms',perf)
    html+="""<p>F 系列 4,739 帧，单进程、OpenCV 单线程，交替顺序各两轮，仅计追踪 update，不含 D7、解码、显示、SDK 及编码。不能换算为实时工作台帧率。接续只在稳定空间锁定之后允许，最长连续跨度 1.5 秒；重获身份仍需原有四帧确认，新检查只能否决相似候选。没有改变 V15.15，也没有控制云台。</p><h2>数据与复算</h2>"""
    for name,label in [('main','54 段对照'),('gaps','失锁及光流'),('stress','选框偏移'),('controls','故障注入'),('ablation','消融'),('excluded_diagnostic','中止记录'),('latency','耗时'),('frames','逐帧输出'),('sources','来源'),('versions','版本')]:html+=f'<a href="{name}.csv">{label}</a>'
    html+='</html>'
    for path in re.findall('(?:src|poster|href)="([^"]+)"',html):assert (OUT/path).is_file(),path
    (OUT/'report.html').write_text(html,encoding='utf8');print('PASS',items,perf)
if __name__=='__main__':main()
