"""Reproducible, portable HTML, contact sheet and timeline from replay outputs only."""
from inputs import *
import ast,hashlib,base64,io,html
from itertools import groupby
from PIL import Image,ImageDraw,ImageFont
from v15_8.spatial import METHODS

def font(size):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
def table(head,body):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in head.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in body)+'</tbody></table></div>'
def image(im,name):
    im.save(OUT/name);buf=io.BytesIO();im.save(buf,'PNG');return '<img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'">'

def main():
    summary=rows(OUT/'summary.csv');tr=rows(OUT/'trials.csv');syn=rows(OUT/'synthetic.csv');episodes=rows(OUT/'episodes.csv');sources0=sources();fr={}
    for x in rows(OUT/'frames.csv'):fr.setdefault((x['key'],x['method']),[]).append(x)
    for x in rows(OUT/'versions.csv'):assert hashlib.sha256((ROOT/x['file']).read_bytes()).hexdigest()==x['sha256']
    assert len(fr)==16*len(METHODS) and len(syn)==90
    metrics=[];neg=0
    for s in sources0:
        k=s['key'];ref=s['proxy']-1
        for ver in METHODS:
            a=fr[k,ver];assert len(a)==s['n'] and all(x['ts_ns']==y['ts_ns'] for x,y in zip(a,fr[k,'C']))
            if ver=='V15.8':
                for i,x in enumerate(a):
                    if x['reason'].startswith('restored'):
                        assert all(int(q['dv'])>=3 and int(q['ap'])>=3 and q['route']==x['route'] for q in a[i-3:i+1])
                    if x['state']!='LOCK' or not x['z_m']:assert not x['candidate_mm']
            rec=next(x for x in tr if x['key']==k and x['method']==ver);loss=int(rec['loss'])-1
            if s['case'] in ('C04','C05') and ver=='V15.8':neg+=len(a)-loss
            lock=[x['state']=='LOCK' for x in a];last=max([i+1 for i in range(ref,len(a)) if not lock[i]] or [ref]);tail_s=(int(a[-1]['ts_ns'])-int(a[last]['ts_ns']))/1e9 if last<len(a) else 0.
            delta=[]
            for on,group in groupby(range(ref,len(a)),key=lock.__getitem__):
                ix=list(group)
                if not on and ix[0]!=ref:delta.append((ix[0]+1,ix[-1]+1))
            metrics.append(dict(key=k,method=ver,tail_s=round(tail_s,3),re_loss_intervals=delta,unchanged_after_first=bool(lock[-1] and not delta),stable3=int(tail_s>=3 and bool(a[-1]['z_m']) and bool(rec['lock3_ms'])),active_negative_frames=sum(x['state']!='RESELECT' for x in a[loss:]) if s['case'] in ('C04','C05') else ''))
    write('continuity.csv',metrics);print('negative',neg,'active',sum(x['active_negative_frames'] or 0 for x in metrics if x['method']=='V15.8'));print([x for x in metrics if x['method']=='V15.8' and x['key'].endswith('C02')]);assert neg==1786
    names={'B':'V15.6-B','C':'V15.6-C','V15.7':'V15.7','strict':'仅严格重入','no_scale':'去掉尺度约束','no_temporal':'位移仅单帧确认','no_rebase':'不更新距离参考','no_anchor':'不复核初始尺度','V15.8':'V15.8 完整'}
    items=[s for s in sources0 if s['case']=='C02'];grid=Image.new('RGB',(1400,830),'#f5f8fa');d=ImageDraw.Draw(grid)
    colors={'depth':'#00776e','visual':'#ec9a32','wait':'#bfcfdc','terminal':'#596e83','marker':'#c63555'}
    for j,(key,txt) in enumerate(zip(colors,['有深度锁定','仅图像锁定','搜索 / 复核','需重新框选','重现参考帧'])):
        x=24+j*270;d.rectangle((x,18,x+25,43),fill=colors[key]);d.text((x+38,14),txt,fill='#153047',font=font(23))
    for j,s in enumerate(items):
        k=s['key'];y=73+188*j;n=s['n'];d.text((21,y),k+'    第 1 至 '+str(n)+' 帧',font=font(24),fill='#153047');x=lambda i:round(184+1190*i/n)
        for z,method in enumerate(['C','V15.7','V15.8']):
            a=fr[k,method];v=y+39+z*43;d.text((22,v-3),names[method],font=font(22),fill='#153047')
            for i,t in enumerate(a):
                kind=('depth' if t['z_m'] else 'visual') if t['state']=='LOCK' else 'terminal' if t['state']=='RESELECT' else 'wait'
                d.rectangle((x(i),v,x(i+1)-1,v+30),fill=colors[kind])
        u=x(s['proxy']-1);d.line((u,y+34,u,y+158),fill=colors['marker'],width=3);d.text((u+5,y+1),'#'+str(s['proxy']),fill=colors['marker'],font=font(21))
    sheet=Image.new('RGB',(1248,540),'#102a40');ds=ImageDraw.Draw(sheet)
    for j,s in enumerate(items[2:]):
        sel,ts,im,dep,_=load(s);a=fr[s['key'],'V15.8'];rest=[i for i,x in enumerate(a) if x['reason']=='restored_shift'];assert len(rest)==2
        for col,i in enumerate([19,*rest]):
            l=col*416;t=j*270;sheet.paste(Image.fromarray(im[i,:,:,::-1]),(l,t+42));e=a[i];ds.text((l+10,t+5),f"{s['key']}   #{i+1}   "+['遮挡前','移位恢复','再次恢复'][col]+f"   {float(e['z_m'])*1000:.0f} mm",font=font(19),fill='white')
            for box,clr in [(sel[3],'#ffb142'),(ast.literal_eval(e['box']),'#35ffca')]:
                x,y,b,h=box;ds.rectangle((l+x,t+42+y,l+b-1,t+42+h-1),outline=clr,width=2)
    page=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V15.8｜纸盒移位与身份恢复</title><style>body{background:#eef3f5;margin:0;color:#18364b;font:16px/1.75 'Microsoft YaHei',sans-serif}main{max-width:1090px;margin:auto;background:white;padding:4vw}h1,h2{line-height:1.35}h2{margin-top:32px;border-top:1px solid #d6e1e7;padding-top:22px}small,figcaption{color:#486474}strong,a,small{color:#03655a}aside{padding:16px;background:#fff3da;border-left:5px solid #e29c31}table{border-collapse:collapse;width:100%;font-size:15px;white-space:nowrap}th,td{padding:8px;text-align:left;border-bottom:1px solid #d6e2e7}th{background:#163347;color:white}tr:nth-child(even){background:#eff5f7}.scroll{overflow:auto}img{display:block;width:100%;margin-top:16px} @media print{main{padding:0}img,table{break-inside:avoid}.scroll{overflow:visible}}</style><main><small>AURORA S　 /　V15.8　 /　PC 离线回放　 /　2026 年 12 月 24 日录像</small><h1>遮挡后，移位的纸盒能否找回？</h1><p><strong>4 段移位录像都在结束前恢复锁定，但只有 1 段首次恢复后没有再次中断。</strong>旧版未能稳定恢复的后两段，首次恢复后分别保持 59、194 帧，再次中断 7 帧后恢复。8 段移走或替换录像，首次失锁后未见重新接管。</p><aside>这是在已知失败样本上研发后做的回归，不是独立验收。同样纹理、同样深度或尺度变化也合理的复制品仍可造成误锁。暂不将输出接入云台或机器人。</aside>
    <h2>01　哪些时候重新锁定了？</h2>''',image(grid,'timeline.png'),'''<figcaption>图 1　C02 移位录像。每组横轴为该片段的帧号，同一组上下严格对齐，不同组时长不同。A、B 为两批录像，数字为轮次。红线为历史复核给出的重现参考帧，不是物理时刻真值。</figcaption>''',image(sheet,'returns.png'),'''<figcaption>图 2　第二批 C02 实拍原图，叠加初始选区（橙）和当前框（绿，重合时覆盖橙色）。数值为当帧跟踪区域的光轴深度，未经尺量校准，不是目标移动距离。第一次找回后两段都发生了中断。</figcaption>''']
    t=[r for r in tr if r['method']=='V15.8' and r['case']=='C02'];mt={r['key']:r for r in metrics if r['method']=='V15.8'}
    page+=[table('片段 重现参考帧 重新锁定帧 连续确认/ms 锁定/参考后帧 再失锁帧段 片尾连续锁定/s',[[r['key'],r['proxy'],r['restores'],r['lock3_ms'],r['post_lock']+'/'+r['post_n'],str(mt[r['key']]['re_loss_intervals']) if mt[r['key']]['re_loss_intervals'] else '无',mt[r['key']]['tail_s']] for r in t]),'''<p>连续确认耗时从参考帧到连续 3 个有深度的锁定帧中的第 3 帧，和算法内部恢复前的 4 帧确认分开计。B2 片尾只有约 2.3 秒连续锁定，若要求片尾至少 3 秒，则移位仅 3/4 达标，不能称为无中断跟随。</p>
    <h2>02　同帧对照与单模块消融</h2>''',table('方案 原位/4 移位/4 暂停帧 暂停率 再失锁次数 距离候选帧 负例再锁帧',[[names[r['method']],r['C01'],r['C02'],r['paused'],r['pause_pct']+'%',r['losses'],r['post_candidates'],r['neg_locks']] for r in summary]),'''<p>前两列按场景计数：参考帧之后出现过连续 3 帧有深度的锁定，且片尾锁定连续 ≥2 秒、最后一帧有深度。暂停率按 8 个原物返回片段参考帧起共 1,760 帧加权，非 LOCK 均算暂停。距离候选为 D7 滤波后的可用结果，不代表允许运动。负例统计从各版本首次失锁起算，含场景稳定前与超时后，不将连续视频帧当作独立样本。</p>
    <p>仅严格重入保留短时二维跟踪，但拒绝无深度恢复。V15.7 的三次纯图像恢复共 15 帧（C05 9 帧、C02 6 帧）在严格版和完整版本中均未再现。不能把这些早于参考帧的可疑框直接认定为锁到了替代物。V15.8 的 C04、C05 失锁后 1,786 帧无锁定、无距离候选，其中也有超时后等待人工重选的帧。</p>
    <p>不更新距离参考，再失锁从 3 次增加至 7 次；不复核初始尺度，B2 的最后恢复从第 319 帧推迟至第 334 帧。去掉尺度约束或改用单帧位移确认，在这批录像上汇总指标不变，需要合成反例进一步检验。</p>
    <h2>03　算法怎么判断？</h2><p>选框后冻结初始纹理与深度。已经锁定时可短时只看图像（距上次有效测距最多 0.65 秒），但不借用旧距离。失锁后沿用原搜索时限。普通复核因深度矛盾被拒绝时，再从图像独立估计尺度。整框和局部纹理分数都须 ≥0.89，竞争候选分差须 ≥0.075。至少 3 个支持外观的局部区域还须具有互相一致的有效深度。</p>
    <p>近似刚性、正视目标的尺度 s 与深度 Z 应呈反向变化。位移分支要求 |ln(sZ/Z₀)| ≤ 0.135，且 |ln(Z/Z历史)| ≤ 0.32；Z₀ 是选中时的深度。已证实位移后，若外观 ≥0.95、尺度回到 1 且深度与初始值对数差 ≤0.06，可复核初始位置假设。连续四帧通过且冷却期结束才恢复并更新当前距离参考。原模板不更新。B1、B2 首次恢复时整框估计分别为 1.10、1.05 倍。该方法使用图像尺度和光轴深度，未实现完整三维轨迹预测。</p>
    <h2>04　合成压力测试：哪些情况仍会错？</h2><p>用实拍选区纹理构造 15 类场景，每类每版计 100 帧，含遮挡期。表中为错误输出目标框的帧数，不是实拍误锁率。</p>''']
    lookup={(x['case'],x['method']):x for x in syn};examples={'wrong_scale':'更近但尺寸不变','wrong_direction':'更近反而缩小','two_equal':'两个等强候选','brief':'仅出现两帧的复制品','same_clone':'完全相同的替代物','scaled_clone':'符合透视变化的替代物'}
    page+=[table('场景 V15.7 去尺度 单帧确认 V15.8',[[label]+[lookup[c,k]['wrong'] for k in ['V15.7','no_scale','no_temporal','V15.8']] for c,label in examples.items()]),'''<p>去掉尺度检查，两种不合理的替代物各误锁 55 帧。单帧确认会误接管瞬时复制品 2 帧。完整版本可拒绝这些反例，但在两类不可区分的替代物上各误锁 55 帧。尤其“符合透视变化的替代物”与原物靠近的合成输入完全相同，只有身份标签相反；旧版对二者都拒绝，新版对二者都接受。这是增加恢复能力带来的实际风险。</p>
    <h2>05　数据边界与复核入口</h2><p>两批各 8 段，2,425 + 2,435 帧，均为 416×224，遮挡提示设定 3 秒。16 段共有 96 个事件。B/C 状态、原因及框合计 9,720 项逐帧组合与实测一致。所有版本用同一选框、选中图和深度，初始化时间设为首帧前 66.67 毫秒，距离滤波重新初始化。A 批重现参考取历史审计 summary.csv，B 批取 proxies.csv，只在评估时使用。参考点由纹理、深度覆盖等估计，可能受算法相关性影响。无独立逐帧身份真值，不能把锁定率称为正确率。</p><p>下一轮应分开采集仅前后移动、仅横移、同款替换且距离匹配三类未见场景，固定参数，记录真实返回时刻及身份。开录前应先核对新版本列名与文件夹，避免把旧工作台录像当作在线对照。</p>''',' · '.join(f'<a href="{k}.csv">{v}</a>' for k,v in [('sources','录像索引'),('summary','汇总'),('trials','逐次结果'),('episodes','锁定区间'),('continuity','连续性'),('frames','逐帧证据'),('synthetic','合成反例'),('versions','源码校验')]),'</main></html>']
    (OUT/'report.html').write_text('\n'.join(page),'utf8');print(OUT/'report.html')
if __name__=='__main__':main()
