"""Local review page. Fail if the archived baseline or the tested candidate changed."""
from pathlib import Path
import sys,hashlib,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_13.evaluate import ROOT,OUT,OLD,NEW,records,cv,Counter

def read(k):return records.rows(OUT/(k+'.csv'))
def sub(data,**kw):return [r for r in data if all(r[k]==str(v) for k,v in kw.items())]
def table(head,items):return '<div><table><tr>'+''.join('<th>'+i+'</th>' for i in head)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(i)+'</td>' for i in item)+'</tr>' for item in items)+'</table></div>'
def total(rr,k):return sum(int(r[k]) for r in rr)
for v in read('versions'):assert hashlib.sha256((ROOT/v['file']).read_bytes()).hexdigest()==v['sha256']
src=read('sources');rr=read('trials');pert=read('perturb');syn=read('synthetic');splice=read('splice')
assert len(src)==len({s['trial'] for s in src}) and len(rr)==2*len(src)
for f,n in [('E09.mp4',335),('E09_slow.mp4',42)]:
    cap=cv.VideoCapture(str(OUT/f));assert sum(1 for _ in iter(lambda:cap.read()[0],False))==n;cap.release()
assert len(pert)==96 and len(syn)==36 and len(splice)==8
assert [r['key'] for r in rr if int(r['changed'])]==['E09']
assert [r['case'] for r in pert if r['risk']=='1']==['E07']
assert not any(int(r['risk']) for r in sub(pert,method=NEW))
assert len(sub(pert,method=NEW,case='E09',status='CONTINUOUS'))==12
assert all(not int(r['after_loss_lock']) and not int(r['after_loss_can']) for r in sub(rr,group='negative'))
assert [(a['first'],a['after_lock'],a['post_can']) for a in sub(rr,key='E09',method=NEW)]==[('103','233','81')]
missing='、'.join(k for k in ['E01','E08'] if not sub(src,key=k)) or '无'
page=f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V15.13 | 自适应纹理分区</title>
<style>body{{margin:32px auto;padding:0 16px;max-width:1020px;background:#f2f7fa;color:#183449;font:16px/1.75 'Microsoft YaHei',sans-serif}}header,section{{background:white;border-radius:12px;padding:18px 24px;margin:18px 0;border:1px solid #d7e5ed}}small{{color:#446174}}div{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:15px}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #e0e9f0}}th{{color:white;background:#153448}}a,b{{color:#006b61}}a{{margin-right:12px}}h1,h2{{line-height:1.3}}h2{{font-size:21px}}img,video{{width:100%;max-height:58vh;object-fit:contain;background:#0d1e2e}}aside{{padding:12px 15px;border-left:4px solid #ce832e;background:#fff5e6}}</style>
<small>2026-12-26　/　Aurora S　/　PC 开发集离线回放 · V15.13</small><h1>纹理集中在物体上方时，怎样恢复原目标？</h1>
<header><b>E09 第 103 帧恢复，直到第 335 帧未再中断。</b> 新版优先保留原有自动选框和有效的固定复核区；当固定分区无法工作时，改选多个不同位置的纹理区域。<p>共 {len(src)} 段真实历史采集、{total(src,'n'):,} 帧。人工中止记录不计入分母。待补实物试次：{missing}。当前结果不代表新实物验收或板端性能。</p></header>
<section><h2>01　同一初始选框，不同复核区域</h2><img src="layout.png" alt="旧版固定四区和新版三个自适应区域"><p>40×40 像素的修正框不变。旧版只有两个分区纹理足够；新版选取三个 12×12、互不重叠的区域。只读初选帧的灰度、局部梯度与有效深度，不在恢复后重建身份。13 个尺度均能生成复核区。若原尺度仍不能建成有效组合，则提示重选，不以 92.1 分的原框质量替代恢复能力。</p>
<video controls muted preload=metadata src="E09_slow.mp4" poster="restored.jpg"></video><a href="E09.mp4">完整同帧对照</a><a href="E09_slow.mp4">四分之一速 · 第 89–130 帧</a><a href="restored.jpg">第 103 帧</a>
<p>自动稳定提示为第 100 帧，第 100–103 帧连续确认，恢复帧外观 3 票、深度 3 票。恢复后锁定 233/233 帧，距离候选 226 帧；人工确认后锁定 85/85 帧，距离候选 81 帧。锁定标记不是逐帧身份真值。</p></section>
<section><h2>02　原框回归：改进集中在 E09</h2>"""
items=[]
for method in (OLD,NEW):
    ret=sub(rr,group='return',method=method);neg=sub(rr,group='negative',method=method)
    items.append([method,len(ret),sum(bool(a['first']) for a in ret),len(sub(ret,status='CONTINUOUS')),len(sub(ret,status='BREAK')),total(neg,'after_loss_lock'),total(neg,'after_loss_can')])
page+=table(['版本','返回场景','曾恢复','恢复后未再断','中途再断','负样本再锁帧','负样本距离候选帧'],items)
neg=sub(rr,group='negative',method=NEW)
page+=f"<p>原始选框仅 E09 的逐帧状态、原因、位置或距离输出出现差异。{len(neg)} 次移走及替换中，确认后实际搜索至少 3 秒的有 {sum(float(r['post_search_s'])>=3 for r in neg)} 次。负样本两版都采用 15 秒搜索预算；没有再接管不等于已经证明能拒绝所有替代物。</p>"
items=[]
for a,b in zip(sub(rr,batch='E',method=OLD),sub(rr,batch='E',method=NEW)):
    def show(r):return r['first'] or ('未接管' if r['group']=='negative' else '未失锁' if r['status']=='NO_LOSS' else '未恢复')
    items.append([a['key'],show(a),show(b),b['adaptive_scales'],b['post_lock']+'/'+b['post_n'],b['post_can']])
page+=table(['试次','旧版恢复帧','新版恢复帧','新增分区尺度数','新版确认后锁定','距离候选帧'],items)
page+='<p>已保留 V15.11 原始评分及原始区域选择。新版在选择阶段新增独立可恢复性检查，补充缺失分区并检查其余表面，不通过降低票数换取恢复。普通保留原框且未启用分区的路径仍沿用原逻辑。</p></section>\n<section><h2>03\u3000选框偏差与替换风险</h2><p>每段设置上、下、左、右、内缩、外扩各 2 或 4 像素，共 12 个变体。E05、E06、E09 计恢复后持续锁定；E07 计未再接管。不是独立实物重复。</p>'
items=[]
for case in ('E05','E06','E07','E09'):
    wanted='ABSENT' if case=='E07' else 'CONTINUOUS';items.append([case,'未接管' if case=='E07' else '恢复后未再断',*[str(len(sub(pert,case=case,method=k,status=wanted)))+'/12' for k in (OLD,NEW)]])
page+=table(['场景','指标',OLD,NEW],items)
page+="""<aside>E07 原始实物选框两版均未接管。离线每边内缩 2 像素后，旧版在人工确认后的 212 帧中锁定替代物 137 帧，输出 111 帧距离候选。初版方案也有此问题。最终版对保留外围的回退路径同样检查纹理与深度，以上两项均为 0，确认后实际搜索 6.87 秒。</aside>
<p>用同一失锁历史拼接 40 帧原物或替代物，缩框后新版对原物锁定 37 帧、替代物 0 帧。属于人工构造对照，并非新增实物证据。E05 右移或下移 4 像素、E06 外扩 4 像素仍未恢复。</p></section>
<section><h2>04　复制纹理带会怎样？</h2><p>将 E09 录像回放到第 99 帧后，分别插入 14 帧固定观测。下表为锁定帧数。仅有纹理分区并不足以排除复制上部特征的替代物，还要核对原目标表面的其余区域。</p>"""
labels={'same_frame':'同一原物','copied_band':'上部不变，其他区域变暗','different_body':'上部不变，其他区域换成随机纹理','body_depth_conflict':'其他区域深度冲突','duplicate':'两处相同候选','missing_z':'无深度','missing_tile':'去掉一处纹理','cut_E07':'切入 E07 替代物','identical_clone':'完全相同的像素与深度'}
page+=table(['构造输入','固定分区','仅自适应分区','附加表面核验'],[[title,*[sub(syn,test=k,method=m)[0]['locked'] for m in ('fixed','adaptive_only',NEW)]] for k,title in labels.items()])
page+='<p>完全相同观测仍无法辨别真实身份。当前方案曾利用 E09 及 E07 扰动样本定位问题，不应直接替换在线算法。建议下一轮独立实物试验采用同标签、不同主体、相同距离的物体做正反对照。</p></section><section><h2>证据清单</h2>'
page+=''.join(f'<a href="{name}.csv">{title}</a>' for name,title in [('sources','来源'),('trials','逐试次'),('frames','E 组逐帧'),('perturb','选框扰动'),('synthetic','构造测试'),('splice','拼接对照'),('versions','版本'),('excluded','排除项')])+'</section></html>'
for name in re.findall(r'(?:href|src|poster)="([^"]+)"',page):assert (OUT/name).exists()
(OUT/'report.html').write_text(page,encoding='utf8');print('PASS',len(src),total(src,'n'),missing)
