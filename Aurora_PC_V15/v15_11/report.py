"""Generate the local evidence page from the final run. Refuse stale code or inconsistent counts."""
from pathlib import Path
import sys,hashlib,re
from html import escape
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_11.evaluate import ROOT,OUT,records,BASE,NEW,ABL,cv,Counter

def read(name):return records.rows(OUT/(name+'.csv'))
def table(head,lines):
    return '<div class="table"><table><thead><tr>'+''.join('<th>'+escape(t)+'</th>' for t in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in lines)+'</tbody></table></div>'
def get(rows,**kw):return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
def total(rows,k):return sum(int(r[k] or 0) for r in rows)
def continuous(rows):return len(get(rows,status='CONTINUOUS'))
def count(rows):return f'{continuous(rows)} / {len(rows)}'
def dist(rows):return Counter(r['status'] for r in rows)
for a in read('versions'):assert hashlib.sha256((ROOT/a['file']).read_bytes()).hexdigest()==a['sha256']
rr=read('trials');hist=read('transfer');cut=read('challenge');src=read('sources');orig=get(rr,offset=0);recent=get(rr,batch='recent',group='return');old=get(orig,batch='history',group='return')
assert len(src)==32 and total(src,'n')==10628 and len(hist)==180 and len(cut)==54
assert len({a['trial'] for a in src})==32
for method in (BASE,NEW):
    group=get(orig,method=method,group='negative');assert len(group)==13 and not total(group,'after_loss_lock') and not total(group,'after_loss_can')
    assert sum(float(r['post_search_s'])>=3 for r in group)==10
    assert [total(get(old,method=method),k) for k in ['stable','ref_lock','ref_n','ref_can','re_losses']]==[15,3544,3704,3270,5]
    assert total(get(orig,group='motion',method=method),'ref_lock')==251
    assert total(get(recent,offset=0,method=method),'ref_can')==693
    assert not total(get(recent,method=method),'early')
for k in (2,4):assert continuous(get(recent,method=NEW,offset=k))==18
assert continuous(get(recent,method=BASE,offset=2))==15
assert continuous(get(hist,method=BASE))==35 and continuous(get(hist,method=NEW))==50
assert len(get(hist,method=NEW,status='INVALID'))==12
for a,b in zip(hist[::2],hist[1::2]):
    assert a['trial']==b['trial'] and a['variant']==b['variant']
    if a['status']!='INVALID':assert a['status']==b['status']
for name,n in [('D04-2_R2.mp4',477),('D04-2_R2_slow.mp4',53)]:
    cap=cv.VideoCapture(str(OUT/name));assert sum(1 for _ in iter(lambda:cap.read()[0],False))==n;cap.release()
page="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V15.11　选框鲁棒性 | 录像对照</title>
<style>body{font:16px/1.75 'Microsoft YaHei',sans-serif;max-width:1050px;margin:35px auto;padding:0 14px;color:#162e41;background:#f2f6f8}header,section{background:white;border:1px solid #d3e1e8;border-radius:12px;padding:18px 25px;margin:15px 0}h1,h2,h3{line-height:1.35}h2{font-size:22px}small,figcaption{color:#456173}video,img{display:block;width:100%;max-height:65vh;object-fit:contain;background:#0b1c2c}table{font-size:15px;width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px 12px;border-bottom:1px solid #dfe7ef}th{color:white;background:#19374b}.table{overflow:auto}b,a{color:#00685b}a{margin-right:15px}aside{background:#fff4e0;padding:12px;border-left:4px solid #cf7821}nav{padding-top:10px}figure{margin:10px 0}figcaption{padding:6px 0;font-size:14px}</style>
<small>AURORA S　/　V15.11　/　PC 离线复算　/　2026-12-25</small>
<h1>鼠标框偏了，纸盒还能找回来吗？</h1>
<header><b>近期 3 段后移录像，初始框扰动 2 像素：恢复后持续锁定从 15/18 提高至 18/18。</b> 早期 15 段返回录像中，从 35/90 提高至 50/90。改善主要来自原本无法初始化的框，未解决所有中断。<p>32 段、10,628 帧均为已有录像。不同选框重复使用同一段图像、深度与时间戳，不是独立样本。锁定状态不是身份真值。未更换在线算法或驱动执行机构。</p></header>
<section><h2>01　D04 第二次后移：初始框向右偏 2 像素</h2><figure><img src="selection.png"><figcaption>真实选框帧局部放大。青色表示与选框中心深度相近并且连通的像素，不是人工标注的物体轮廓。</figcaption></figure>
<p>原框 51×55 像素，同深度前景占 52.4%。V15.11 将追踪区域改为 40×40 像素，前景占 89.5%。框内背景减少，仍保留外围纹理用于排除相似物。质量评分综合前景占比、有效核心数和纹理强度，并非概率。</p>
<video controls muted playsinline preload=metadata poster="recovery.jpg" src="D04-2_R2_slow.mp4"></video><nav><a href="D04-2_R2_slow.mp4">四分之一速 · 第 95–147 帧</a><a href="D04-2_R2.mp4">完整 477 帧</a><a href="recovery.jpg">第 116 帧</a></nav>
<p>同一偏移下，旧版后移后没有恢复。新版第 116 帧重新锁定，随后 362 帧未中断。两版均从原始录像离线复算；右侧再失锁次数不包含首次失锁，不能单凭该数字判断是否恢复。</p></section>
<section><h2>02　把初始化失败也计入分母</h2><p>每段输入分别向左、右、上、下平移，或四边同时内缩、外扩。每种幅度 6 个变体。成功指初始化稳定、观察到失锁、恢复并持续锁定至片尾。</p>"""
page+=table(['录像与扰动','V15.10','V15.11','差值'],[[label,count(get(ds,method=BASE)),count(get(ds,method=NEW)),f"{continuous(get(ds,method=NEW))-continuous(get(ds,method=BASE)):+d}"] for label,ds in [('近期 D04 · 2 像素',get(recent,offset=2)),('近期 D04 · 4 像素',get(recent,offset=4)),('早期 15 段 · 2 像素',hist),('合计 18 段 · 只算 2 像素',hist+get(recent,offset=2))]])
page+='<h3>早期 90 组：选框修复后的去向</h3>'
page+=table(['版本','持续锁定','中途再断','未恢复或末帧失锁','初始化失败'],[[k]+[dist(get(hist,method=k))[s] for s in ('CONTINUOUS','BREAK','NO_RETURN','INVALID')] for k in [BASE,NEW]])
page+="""<p>旧版无法初始化的 35 组中，23 组能重新建立初始选区。其中 15 组持续锁定、6 组中途再断、2 组未恢复或末帧失锁；12 组仍无法初始化。其余 55 组的结果类别未变。过小或深度不可靠的选框仍需重选。</p></section>
<section><h2>03　没有扰动时的代价</h2>"""
page+=table(['原选框','旧版首次恢复','新版首次恢复','旧版参考后锁定','新版参考后锁定','距离候选帧（旧→新）'],[[a['key'],a['first'],b['first'],a['ref_lock']+'/'+a['ref_n'],b['ref_lock']+'/'+b['ref_n'],a['ref_can']+' → '+b['ref_can']] for a,b in zip(get(recent,method=BASE,offset=0),get(recent,method=NEW,offset=0))])
page+="""<p>统一参考起点沿用旧版复核的第 109、111、100 帧。三次恢复后均无再失锁，但参考后锁定为 714/725 → 708/725，少 6 帧。距离候选均为 693/725。早期 15 段参考后锁定 3,544/3,704，距离候选 3,270 帧，再失锁 5 次，新旧一致。连续运动参考后均锁定 251/251 帧。</p>
<p>首版自动修正使早期 D04 的距离候选由 210 降至 113 帧。最终版仅在前景基本完整、位置可靠时统一宽框；原有外围校验会丢失时优先保留有效原框。该历史片段回到 210 帧。</p></section>
<section><h2>04　修正选框和多区域复核各贡献了什么？</h2>"""
page+=table(['设置','D04 · 2 像素持续锁定','D04 · 4 像素持续锁定','深度冲突构造测试锁定帧'],[[label,count(get(recent,method=k,offset=2)),count(get(recent,method=k,offset=4)),get(cut,test='depth_conflict',method=k,cover=0)[0]['locked']+' / 14'] for k,label in [(BASE,'V15.10'),(ABL,'只修正选框'),(NEW,'修正＋候选复核')]])
page+="""<p>近期恢复改善由选框修正带来。对修正框，新增最多四个不重叠的局部区域检查同一尺度和位置，至少三个具有一致深度，存在空间分离的近似竞争峰则拒绝。复核只可否决，不能绕过原有连续确认门槛。单独构造的双等峰测试触发拒绝，未将其算作实物结果。</p>
<p>人为在第 323 帧替换输入，深度冲突时只修正选框会保留 8 帧二维锁定，完整版本为 0。深度彻底缺失时，新版仍暂时保留 8 帧二维锁定，未输出深度；若先遮挡再缺深度，则不恢复。像素及深度完全相同的替身仍无法辨别。</p></section>
<section><h2>05　移走与相似物替换</h2><p>13 个原始负样本，两版都使用 15 秒加长搜索支路进行压力测试。均未见失锁后再锁定或距离候选，但只有 10 段在人工确认后仍搜索至少 3 秒。不能把停止搜索当成正确拒绝。</p>"""
page+=table(['近期负样本','人工确认后仍在搜索','2 像素有效初始化','4 像素有效初始化'],[[r['key'],f"{float(r['post_search_s']):.3f} 秒"]+[str(len(get(rr,batch='recent',method=NEW,key=r['key'],offset=off,status='ABSENT')))+' / 6' for off in [2,4]] for r in get(orig,group='negative',batch='recent',method=NEW)])
page+="""<aside>D09 有效时间仍只有 0.80 秒，不能验收。两个向内缩 4 像素的替换测试只剩 16×14 像素，低于 18×18 下限，按初始化失败保留，不计入安全拒绝。建议下轮独立采集原框、偏移框、同距离替换，确认时不等待算法恢复。</aside></section>
<section><h2>06　数据与复现</h2><p>首帧只使用操作者选框、图像和同步深度选区，不使用后续结果挑框。扰动试验中，同一录像、同一有效选区和相同判断策略重复出现时复用重放结果。原选框按版本独立复算。未使用人工事件标签驱动追踪。试次状态仅用于行为复核。</p>"""
page+=' '.join(f'<a href="{x}.csv">{label}</a>' for x,label in [('trials','原框与近期扰动'),('transfer','早期扰动'),('challenge','构造测试'),('decisions','选定片段逐帧'),('sources','输入清单'),('versions','代码指纹')])+'</section></html>'
for name in re.findall(r'(?:href|src)="([^"]+)"',page):assert (OUT/name).is_file(),name
(OUT/'report.html').write_text(page,encoding='utf8');print('PASS: tested data, links and movie lengths')
