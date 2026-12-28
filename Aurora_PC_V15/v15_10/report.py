"""Build the bounded offline comparison, with checks against the actual tables."""
from pathlib import Path
import sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_10.evaluate import ROOT,OUT,records,cv
from html import escape

def read(name):return records.rows(OUT/(name+'.csv'))
def table(head,body):
    return '<table><thead><tr>'+''.join('<th>'+escape(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in line)+'</tr>' for line in body)+'</tbody></table>'
for a in read('versions'):assert hashlib.sha256((ROOT/a['file']).read_bytes()).hexdigest()==a['sha256']
sm=read('trials');d=read('decisions');ev=read('events');roi=read('roi_check');stress=read('challenge');src=read('sources')
assert len(src)==32 and sum(int(a['n']) for a in src)==10628
for file,n in [('D04-2.mp4',477),('D04-2_slow.mp4',37)]:
    v=cv.VideoCapture(str(OUT/file));assert sum(1 for _ in iter(lambda:v.read()[0],False))==n;v.release()
assert (OUT/'frame323.jpg').exists()
def sub(method,group='return',batch='recent'):return [r for r in sm if r['method']==method and r['group']==group and (batch=='all' or r['batch']==batch)]
def total(rows,key):return sum(int(r[key]) for r in rows)
def pair(r):return r['restored_lock']+'/'+r['restored_n']
a=sub('V15.9');b=sub('V15.10');ab=sub('isolate_only');co=sub('coop_only');nc=sub('no_context')
assert [total(x,'restored_lock') for x in [a,b,ab,co,nc]]==[704,714,654,714,714] and total(b,'restored_n')==714
assert [r['restores'] for r in b]==['116','112','103'] and total(b,'reloss')==0
assert total(a,'reloss')==1 and total(b,'handover')==1
for method in ('V15.9','V15.10'):
    past=sub(method,'return','history');assert (len(past),total(past,'ref_lock'),total(past,'ref_n'),total(past,'stable'),total(past,'reloss'))==(15,3544,3704,15,5)
    assert total(sub(method,'motion','history'),'ref_lock')==251
    for k in (method,method+'L'):
        neg=sub(k,'negative','all');assert len(neg)==13 and not total(neg,'after_loss_lock') and not total(neg,'after_loss_can')
        if k.endswith('L'):assert sum(float(r['post_search_s'])>=3 for r in neg)==10
    shifts=[x for x in roi if x['method']==method and x['negative']=='0'];assert len(shifts)==18 and sum(x['status']=='CONTINUOUS' for x in shifts)==15
assert sum(e['check']=='RESELECT' and e['batch']=='prep' for e in ev)==3 and sum(e['check']=='READY' for e in ev)==32
assert all(abs(int(e['visible'])-int(e['reference']))<=2 for e in ev if e['batch']=='recent')
assert len(stress)==27
page="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V15.10 · 纸盒追踪离线复核</title>
<style>body{margin:32px auto;padding:0 16px;max-width:1050px;background:#f2f6f8;color:#132f40;font:16px/1.75 'Microsoft YaHei',sans-serif}h1,h2{line-height:1.4}h2{font-size:22px}header,section{background:white;padding:18px 24px;margin:18px 0;border:1px solid #d5e3e9;border-radius:12px}video{width:100%;max-height:60vh;background:#0b1926}a,b{color:#00746d}a{margin-right:12px}table{width:100%;font-size:15px;border-collapse:collapse}td,th{border-bottom:1px solid #dae4ea;padding:8px;text-align:left}th{color:white;background:#193848}small{color:#406273}aside{padding:12px;border-left:4px solid #cc772a;background:#fff4e7}@media(max-width:700px){body{margin-top:12px}section{overflow:auto;padding:12px}td,th{font-size:13px}}</style>
<small>AURORA S　/　V15.10　/　PC 离线开发集　/　2026-12-25</small><h1>纸盒一直在画面里，为什么追踪会中断？</h1>
<header>同一批原始选框下，三次后移首次恢复后，V15.9 锁定 704/714 帧，V15.10 锁定 <b>714/714 帧</b>。改进集中在第 2 次的 10 帧中断。保留 V15.9 为正式基准，未更改设备或在线算法。<p>这是录像复算的状态统计，不是逐帧身份准确率。32 次实际采集共 10,628 帧，另用 3 段准备中断检查选框。近期片段参与了研发，不是独立验收集。</p></header>
<section><h2>01　关键片段 · 第 310–346 帧，四分之一速</h2><video controls muted playsinline preload=metadata poster="frame323.jpg" src="D04-2_slow.mp4"></video><a href="D04-2_slow.mp4">下载慢放</a><a href="D04-2.mp4">完整版 · 477 帧</a><a href="frame323.jpg">第 323 帧</a>
<p>旧版在第 323 帧整体匹配失败，第 333 帧才恢复。新版只在先前已验证位移、最近 3 帧整体和局部均支持同一位置、当前仍有可靠的外观及深度时允许局部接续。此帧局部相似度 0.941，外围相关性 0.997，外观和深度各 3 票，实测光轴深度 39.60 cm。不是沿用上一帧的框或距离。</p>"""
page+=table(['后移','V15.9 恢复帧','旧版锁定','V15.10 恢复帧','新版锁定'],[[x['key'],x['restores'],pair(x),y['restores'],pair(y)] for x,y in zip(a,b)])
page+="""<p>分母为各次首次恢复帧至末帧（含首帧）。旧版 98.60%，新版 100%，增加 1.40 个百分点。此前 15 次返回片段参考后锁定均为 3,544/3,704，均再失锁 5 次，历史连续运动片段参考后均锁定 251/251 帧。旧问题没有全部解决。</p></section>
<section><h2>02　拆开改动：哪一步起作用？</h2>"""
page+=table(['D04-2 配置','恢复后锁定','再失锁次数','局部接续次数'],[[name,pair(x[1]),x[1]['reloss'],x[1]['handover']] for name,x in [('V15.9',a),('只分开统计恢复票',ab),('只启用局部接续',co),('接续和分开计票',nc),('完整 V15.10（含外围核验）',b)]])
page+="""<p>只分开统计整体/局部的连续确认，会使候选来回切换时难以恢复，单独启用反而中断 10 次。局部接续是本例的主要收益来源。原有恢复仍要求至少 3 票外观、3 票深度、4 帧确认并遵守冷却及超时。外围只可否决，不可独立发起锁定。</p></section>
<section><h2>03　目标移走和替换</h2><p>13 段历史及近期负样本中，标准与长窗口均未记录失锁后再次锁定或距离候选。按确认后有效搜索跨度至少 3 秒，长窗口有 10/13 段达到时长要求。不能把已退出搜索当作成功拒绝。</p>"""
page+=table(['近期试次','标准版确认后搜索','长窗口确认后搜索','结论'],[[x['key'],x['post_search_s']+' s',y['post_search_s']+' s','未接管' if float(y['post_search_s'])>=3 else '证据不足，需复测'] for x,y in zip(sub('V15.10','negative'),sub('V15.10L','negative'))])
page+="""<h3>在第 323 帧人为替换输入，保持 14 帧</h3><p>此处是定向构造测试，不是新增实物实验。表中为锁定帧数，除原画外均希望拒绝。</p>"""
labels={'unchanged':'保持原画','empty':'空场','no_depth':'无深度','conflicting_depth':'深度冲突','cut_D08':'切入 D08 替代物','cut_D09':'切入 D09 替代物','only_copied_core':'保留中心，外围纯色','changed_surround':'保留中心，外围随机纹理','exact_clone':'像素与深度完全相同的替身'}
page+=table(['输入','V15.9','不核验外围','V15.10'],[[label]+[next(a['lock'] for a in stress if a['test']==k and a['method']==m) for m in ('V15.9','no_context','V15.10')] for k,label in labels.items()])
page+="""<aside>完全相同的像素与深度无法区分身份。外围检查仅适用于有可用外围、位置和尺度可比的情况，不能证明对所有相似物都安全。</aside></section><section><h2>04　选框偏差与开录检查</h2>
<p>将初始框分别上下左右平移 2 像素，或每边内缩、外扩 2 像素。3 段 D04 共 18 个变体，两版均仅 15 个恢复后不中断。D04-2 右移或上移无法恢复，D04-3 下移发生再失锁。D08/D09 共 12 个变体中，4 个初始化不成功，余下 8 个未见再接管。变体不是独立试次。</p>
<p>选框深度与开录后前 10 帧的中位深度比较，3 段旧选框均提示重选，32 个正式片段未误拦。该离线检查不能代替开录前实时预览验证。自动提示只判断固定区域是否重新出现稳定纹理和深度，不给追踪器发送返回信号。</p>"""
page+=table(['试次','自动稳定起点帧','旧离线参考帧','人工确认帧'],[[x[k] for k in ('key','visible','reference','confirm')] for x in ev if x['batch']=='recent'])
page+="""<p>起点取连续 4 帧稳定的第一帧，实际提示要等第 4 帧。近期偏差不超过 2 帧，但旧数据中有两次移走场景也提示稳定；不能替代人工身份确认或回填正式时间。</p>
<b>建议：先降低初始框偏移敏感性，保留原始框与候选核心对照；再做独立 D04、D09 同步录像复测。暂不驱动云台。</b></section>"""
page+='<section><h2>05　复核数据</h2>'+''.join(f'<a href="{x}.csv">{name}</a>' for x,name in [('trials','试次'),('decisions','逐帧与接续片段'),('events','事件'),('roi_check','选框扰动'),('challenge','构造测试'),('sources','来源'),('versions','版本')])+'</section></html>'
(OUT/'report.html').write_text(page,'utf8');print('PASS: report, source checks and MP4 frame counts')
