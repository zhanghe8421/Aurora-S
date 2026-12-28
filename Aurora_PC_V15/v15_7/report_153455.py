"""Render a portable review sheet with contact frames from the immutable session."""
from audit_153455 import *
from PIL import Image,ImageDraw,ImageFont
import base64,io

def main():
    checks=rows(OUT/'checks.csv');data=rows(OUT/'frames.csv');sm=rows(OUT/'summary.csv');sus=rows(OUT/'suspects.csv');probe=rows(OUT/'proxies.csv');strict=rows(OUT/'strict_probe.csv')
    assert len(data)==2435 and sum(int(a['post_n']) for a in checks)==681 and len(sus)==3
    assert not any(int(v) for a in checks for k,v in a.items() if k.endswith('_diff'))
    assert not any(int(a['no_depth_candidates']) for a in sm)
    assert [a['restore_frames'] for a in strict]==['105','','','','99','','','']
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
    def table(header,body):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in header.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in body)+'</tbody></table></div>'
    def embed(image,filename):
        image.save(OUT/filename);buf=io.BytesIO();image.save(buf,'PNG');return '<img alt="实验录像关键帧及算法标注" src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'">'
    def tile(key,ids,labels):
        p=S/next(a['trial'] for a in checks if a['key']==key);m=read(p/'trial.json');im,_=raw(p,m['frames']);fr=[a for a in data if a['key']==key];sheet=Image.new('RGB',(416*3,265),'#132637');dr=ImageDraw.Draw(sheet)
        for j,(num,lab) in enumerate(zip(ids,labels)):
            a=fr[num-1];offset=416*j;sheet.paste(Image.fromarray(im[num-1,:,:,::-1]),(offset,41));dr.text((offset+9,6),f'{key}   #{num}   {lab}',fill='white',font=font)
            for box,c in [(m['roi'],'#5ce5ff'),(ast.literal_eval(a['V15.7_replay_box']) if a['V15.7_replay_box'] else None,'#ff9933')]:
                if box:
                    l,t,r,b=box;dr.rectangle((offset+l,t+41,offset+r-1,b+40),outline=c,width=2)
        return sheet
    def combined(tiles):
        image=Image.new('RGB',(1248,265*len(tiles)))
        for i,t in enumerate(tiles):image.paste(t,(0,265*i))
        return image
    collage=combined([tile(a['key'],[20,int(a['start']),int(a['proxy_frame'])],['遮挡前','仅靠图像重新锁定','场景变化参考帧']) for a in sus]);c02=combined([tile(k,frames,['遮挡前','原图匹配恢复','C 版已超时']) for k,frames in [('1-C02',[20,128,143]),('2-C02',[20,111,140])]])
    page=['''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Aurora S｜两轮纸盒实验复核</title><style>body{background:#f1f5f7;margin:0;color:#152a39;font:16px/1.75 'Microsoft YaHei',sans-serif}main{max-width:1070px;margin:auto;padding:4vw;background:white}h1,h2{line-height:1.35}h2{margin-top:32px;border-top:1px solid #d6e1e7;padding-top:22px}small,figcaption{color:#496376}strong,small{color:#12685c}aside{padding:16px;background:#fff4dd;border-left:5px solid #dd8730}table{border-collapse:collapse;width:100%;font-size:15px;white-space:nowrap}th,td{padding:8px;text-align:left;border-bottom:1px solid #d6e2e7}th{background:#163347;color:white}tr:nth-child(even){background:#eff5f7}.scroll{overflow:auto}img{display:block;width:100%;margin-top:16px}a{color:#006e80}code{overflow-wrap:anywhere} @media print{main{padding:0}img,table{break-inside:avoid}}</style><main><small>水下机器人视觉项目　 /　Aurora S　 /　2026.12.24　 /　实物录像与离线复算</small><h1>纸盒遮挡与移位：两轮实验复核</h1>
    <aside><b>原位返回 2/2 次恢复，移位返回 0/2 次持续恢复。</b> 现场 B、C 两版与 V15.7 回放在这两项上的结论相同。V15.7 另外产生三段无距离支持的短暂锁定，不能作为可靠恢复。</aside>
    <p>实验按 C01、C02、C04、C05 完成两轮，另有一次手动中止的 C01（401 帧）未计入。8 份逐帧记录均为 30 列，只有 B 和 C，工作台状态文件也只列出 B、C。<strong>V15.7 没有现场逐帧记录，下列 V15.7 全部为事后回放。</strong> 没有改写录像、工作台或正式算法。</p>
    <h2>01　逐次结果</h2><p>“确认后”从点击确认的下一帧算起。锁定帧数与距离候选帧数分列；候选为 D7 滤波器允许输出的距离，不代表电机动作。确认时间不是物体实际重现时间。</p>''']
    tab=[]
    for a in checks:
        k=a['key'];c,v=[x for x in sm if x['key']==k and x['method'] in ('C_live','V15.7_replay')];assert all(c[t]==v[t] for t in ['post_lock','post_candidates','post_n'])
        tab.append([k,a['frames'],c['restore_frames'] or '—',v['restore_frames']+('（仅二维）' if v['after_2d'] and not k.endswith('01') else '') if v['restore_frames'] else '—',f"{c['post_lock']}/{c['post_n']}",c['post_candidates'],c['final']])
    page.extend([table('轮次-场景 总帧 C现场恢复帧 V15.7回放恢复帧 确认后锁定/总帧 距离候选帧 共同末态',tab),'''<p>C01 原位返回：首次锁定后分别连续保持 168、157 帧至片尾。以原区域外观与近距深度同时恢复为参考，连续 3 帧锁定的确认耗时约 400、333 毫秒；连续 3 帧距离候选约 467、533 毫秒。C04 移走：两版首次失锁后共 433 帧无再锁定。C05 替换：C 现场未重新锁定，V15.7 不能仅凭末态判为安全。</p>
    <h2>02　移位后为什么没有找回？</h2>''',embed(c02,'C02.png'),'''<figcaption>图 1　原录像同视场截帧。蓝框为初始选区，橙框为 V15.7 回放输出，重合时橙框覆盖蓝框。右列为 C 版开始要求重新框选的时刻。帧号从 1 起算。</figcaption>
    <p>两个片段都在 C 版超时前重新出现了外观相似、深度覆盖足够的区域。该区域在画面中仅偏移数个像素，但测得深度明显变小。第一轮剩下 15 帧全部报深度冲突；第二轮剩下 29 帧中有 26 帧报冲突，其余 3 帧处于冷却期。单纯把超时时间拉长，未必能让候选通过深度检查。</p>''',table('轮次 参考帧 初始深度/mm 重现深度/mm 匹配偏移/像素 C深度冲突/剩余帧',[[x['key'],x['proxy_frame'],x['before_mm'],x['after_mm'],x['dx']+'，'+x['dy'],x['C_conflicts']+'/'+x['C_active_after_proxy']] for x in probe if x['key'].endswith('02')]),'''<p>例如第一轮第 128 帧，C 版内部距离参考为 431.8 mm，允许偏差约 56.9 mm；诊断时只查看外观最佳候选，三个局部区域的校正深度约为 360、372、346 mm，均未通过。上表使用整框近距像素中位数，和内部局部深度属于不同口径，不能用作尺量误差。</p>
    <h2>03　为什么需要复核短暂锁定？</h2>''',embed(collage,'suspects.png'),'''<figcaption>图 2　中列橙框为无有效深度时重新给出的目标框，右列为图像和近距覆盖变化的参考时刻，不是人工身份标注。C05 参考帧仅表明选区重新出现不同外观的近物。</figcaption>''',table('场景 帧段 起止秒 首帧外观票/深度票 距离候选帧',[[a['key'],a['start']+'–'+a['end'],a['first_s']+'–'+a['last_s'],a['votes']+'/'+a['depth_votes'],a['candidate']] for a in sus]),'''<p>三段共 15 帧，均起于仅凭图像重新锁定（restored_2d）。其中两段起始框完全相同，为 (212,102,230,118)，明显偏离初始选区。三段结束均早于场景参考帧。不能据此确定锁到了替代物，亦不能把它们算成原物恢复。C05 第一轮第 52 帧另有一帧二维延续，属于首次失锁前的维持，不计入三段重新锁定。</p>
    <p><strong>单变量验证：</strong>仅在失锁搜索期间改用 C 版严格复核，不允许只靠图像重新锁定。三段均消失，C01 恢复帧不变，C02 仍为 0/2。该对照只在内存中运行，未部署。下一步先区分二维候选和已确认锁定，再测试能否用画面尺度变化交叉验证真实前后运动。</p>
    <h2>04　证据与复核方式</h2><p>2,435 帧，416×224；48 个事件均对应同一试次的帧和设备时间戳。确认后合计 681 帧，每次 6.00–6.13 秒。提示间隔 3.000–3.063 秒，并非实测完全遮挡时长。各段平均约 14.00–14.08 帧/秒，最大相邻间隔约 200 毫秒，不能据此认定采集未丢帧。图像、深度、日志及时间戳帧数一致。</p>
    <p>回放取保存的选框、初始图像和深度，首帧前约 66.7 毫秒作为初始化时间，未记录的预热阶段不能还原。B、C 总计 4,870 个逐帧状态、原因和框均与现场一致；距离滤波器重新初始化，未声称逐值相同。未独立标注逐帧身份。非水下或机器人闭环验收。</p>
    <p>参考帧为撤遮提示后连续三帧满足条件的第一帧。C01：初始位置模板相关度≥0.90、近距覆盖≥65%；C02：全图最佳模板相关度≥0.85、匹配区域近距覆盖≥65%；C04：末段模板相关度≥0.9、初始区近距覆盖&lt;5%；C05：初始区近距覆盖≥65%、与初始模板相关度&lt;0.8。近距指 0.25–0.60 米。C02 深度对比取前 40 帧与重现起 12 帧的帧内中位数再取中位数。</p>''',f'<p>原始会话：<code>{S.name}</code></p>',' · '.join(f'<a href="{name}.csv">{label}</a>' for name,label in [('inventory','记录目录'),('checks','完整性'),('events','事件'),('summary','逐次统计'),('frames','逐帧对照'),('transitions','状态变化'),('proxies','参考时刻'),('suspects','异常段'),('C02_probe','深度复核'),('strict_probe','严格复核对照'),('strict_frames','严格复核逐帧'),('versions','版本校验')]),'</main></html>'])
    (OUT/'report.html').write_text('\n'.join(page),'utf-8');print('OK',OUT)
if __name__=='__main__':main()
