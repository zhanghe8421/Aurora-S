"""V15.9 offline report. Real recordings are development data, not independent acceptance."""
from pathlib import Path
import csv,html,base64,io,ast
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/v15_9';OUT.mkdir(exist_ok=True)
def rows(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(h,b):return '<section><table><tr>'+''.join('<th>'+x+'</th>' for x in h)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(y))+'</td>' for y in x)+'</tr>' for x in b)+'</table></section>'
def image(im,name):
 im.save(OUT/name);buf=io.BytesIO();im.save(buf,'PNG');return '<img src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'" alt="'+name+'">'
def main():
 sm=rows(OUT/'summary.csv');tr=rows(OUT/'trials.csv');trans=rows(OUT/'episodes.csv');fr=rows(OUT/'frames.csv')
 def get(m,g):return next(x for x in sm if x['method']==m and x['group']==g)
 methods=['V15.8','depth_only','local_only','V15.9'];labels={'V15.8':'V15.8基准','depth_only':'仅深度异常解耦','local_only':'仅局部核心','V15.9':'V15.9组合'}
 img=Image.new('RGB',(1200,330),'#f6fafc');d=ImageDraw.Draw(img);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18);y=24
 for i,k in enumerate(['D01','D02','D03','D04','D05','D06']):
  d.text((10,y+i*49),k,fill='#18364b',font=font)
  a=next(x for x in tr if x['method']=='V15.8' and x['key']==k);b=next(x for x in tr if x['method']=='V15.9' and x['key']==k)
  for j,(name,r,col) in enumerate([('V15.8',a,'#9fb4c3'),('V15.9',b,'#009a7d')]):
   d.text((55+j*540,y-2+i*49),name,fill='#18364b',font=font);d.rectangle((220+j*540,y+2+i*49,220+j*540+480, y+28+i*49),outline='#d2dfe5')
   n=int(r['ref_n']);lock=int(r['ref_lock']);d.rectangle((220+j*540,y+2+i*49,220+j*540+int(480*lock/n),y+28+i*49),fill=col);d.text((710+j*540,y+1+i*49),f'{lock}/{n}',fill='#18364b',font=font)
 page=['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V15.9 自适应核心区域与深度异常复核</title><style>body{background:#eef4f6;margin:0;color:#17384b;font:16px/1.75 'Microsoft YaHei',sans-serif}main{max-width:1080px;margin:auto;background:white;padding:4vw}h1,h2{line-height:1.4}h2{border-top:1px solid #d5e2e7;padding-top:20px;margin-top:30px}aside{padding:16px;background:#fff3da;border-left:5px solid #df962c}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{padding:8px;border-bottom:1px solid #dce6ea;text-align:left}th{background:#15374a;color:white}tr:nth-child(even){background:#f3f7f9}section{overflow:auto}img{width:100%;display:block;margin:15px 0}small,strong,a{color:#046a5d}</style><main><small>AURORA S / V15.9 / PC离线回放 / 2026-12-24真实录像</small><h1>自适应核心区域与局部深度复核</h1><aside><b>V15.9 在已有27段开发录像上，把D04后移失败修复为可恢复，并将原物返回场景参考后暂停率由V15.8的28.294%降至4.32%。</b> 这些录像参与了算法研发，结论不是独立验收。</aside><p>本轮不连接设备。使用4,860帧早期Aurora录像、2,921帧D系列主轮及D01额外录像，共27段、8,699帧。V15.8保持为正式基准；V15.9只增加自动局部核心选择、局部深度一致性复核和受限的失锁恢复路径。</p><h2>01　改了什么</h2><ul><li>从初始人工框内自动选择纹理丰富、深度覆盖好的核心子区域，不再把整个大框当作唯一身份模板。</li><li>局部候选仍须至少3个外观/深度支持，并经过连续4帧确认；无深度不输出距离。</li><li>已锁定目标可短时维持，但失锁后的局部复核不能绕过原有冷却、深度和身份门控。</li><li>V15.8基准、仅深度解耦和仅局部核心作为消融对照。</li></ul><h2>02　真实录像结果</h2>''']
 page += [image(img,'timeline.png'),'<figcaption>图1：D01-D06确认后参考帧之后的锁定覆盖。绿色是V15.9，灰色是V15.8；不是身份真值。</figcaption>',table(['方案','稳定场景/15','稳定场景/8段旧数据','参考后暂停率','参考后锁定帧','恢复后再次失锁','距离候选'],[[labels[m],get(m,'all')['stable']+'/15',get(m,'AB')['stable']+'/8',get(m,'all')['pause_pct']+'%',get(m,'all')['ref_lock']+'/'+get(m,'all')['ref_n'],get(m,'all')['reloss'],get(m,'all')['ref_can']] for m in methods]),'<p>“稳定场景”要求片尾持续锁定至少2秒；“参考后暂停率”把非LOCK帧计为暂停。V15.9的15/15包括负例拒绝场景的终态评价，不等同于15次身份恢复成功。</p>']
 rowsd=[]
 for k in ['D01','D02','D03','D04','D05','D06','D07','D08','D09','D10']:
  a=next(x for x in tr if x['method']=='V15.8' and x['key']==k);b=next(x for x in tr if x['method']=='V15.9' and x['key']==k);rowsd.append([k,a['ref_lock']+'/'+a['ref_n'],b['ref_lock']+'/'+b['ref_n'],a['restores'] or '—',b['restores'] or '—',a['reloss'],b['reloss'],b['final']])
 page += [table(['场景','V15.8锁定','V15.9锁定','V15.8恢复帧','V15.9恢复帧','V15.8再失锁','V15.9再失锁','V15.9末态'],rowsd),'<h2>03　D04后移专项</h2><p>D04正式大框录像中，V15.8原框连续34帧整框匹配最高仅0.589，随后超时。V15.9不改变原框输出，却在框内自动找到约26×26的纹理核心；局部整体匹配约0.98，4个局部区域提供3～4票深度支持，最终在第111帧恢复，参考后锁定223/226帧，片尾保持LOCK。该结果来自同一原始录像的离线回放，不是重新采集。</p>',table(['对照','局部核心','D04恢复帧','参考后锁定','片尾连续'],[[labels[m],next(x for x in tr if x['method']==m and x['key']=='D04')['inner'],next(x for x in tr if x['method']==m and x['key']=='D04')['restores'] or '—',next(x for x in tr if x['method']==m and x['key']=='D04')['ref_lock']+'/'+next(x for x in tr if x['method']==m and x['key']=='D04')['ref_n'],next(x for x in tr if x['method']==m and x['key']=='D04')['tail_n']] for m in methods]),'<h2>04　安全性与边界</h2><p>D07-D09中V15.9没有重新锁定或输出距离候选，和V15.8一致。相同外观、相同深度和相同尺度的替代物仍然不可辨识；V15.9没有解决这个理论边界。当前报告没有重新运行V15.8的合成压力套件，既有V15.8合成结果仍作为边界参考，不能把本轮真实录像结果外推到任意替代物。</p><p>V15.9的收益来自开发集回归。它不能替代独立实物验证，也没有验证水下、机器人相机运动、云台闭环或两小时稳定性。</p><h2>05　文件与下一步</h2><p>源码：<a href="../../v15_9/adaptive.py">adaptive.py</a>、<a href="../../v15_9/evaluate.py">evaluate.py</a>、<a href="../../v15_9/records.py">records.py</a>。逐帧：<a href="trials.csv">trials.csv</a>、<a href="frames.csv">frames.csv</a>、<a href="summary.csv">summary.csv</a>、<a href="episodes.csv">episodes.csv</a>。V15.8保持未改动。下一步应固定V15.9参数，做独立D04三次和D08/D09延长搜索窗口实验，再决定是否进入实物工作台。</p></main></html>']
 (OUT/'report.html').write_text('\n'.join(page),'utf8');print('saved')
if __name__=='__main__':main()
