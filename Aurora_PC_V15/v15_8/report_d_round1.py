"""Render the first complete live D series and counterexamples. No device access."""
from audit_d_round1 import *
from PIL import Image,ImageDraw,ImageFont
import io,base64,html

def font(size):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
def image(im,name):
    im.save(OUT/name);buf=io.BytesIO();im.save(buf,'PNG');return '<img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'">'
def table(headers,body):
    return '<section><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(y))+'</td>' for y in row)+'</tr>' for row in body)+'</tbody></table></section>'

def main():
    allm,mainset=sources();raw=read(OUT/'frames.csv');summ=read(OUT/'summary.csv');inv=read(OUT/'inventory.csv');scenes=read(OUT/'scenes.csv');probe=read(OUT/'counterfactual.csv');M={m['case']:m for m in mainset};data={k:[a for a in raw if a['case']==k] for k in CASES};stats={(a['case'],a['method']):a for a in summ};assert len(raw)==2921 and len(summ)==30 and not any(int(a['mismatch']) for a in inv)
    d04=[]
    for m in allm:
        if m['case']!='D04':continue
        p=S/m['trial_id'];x,y,r,b=m['roi'];im,d=frames(p,m['frames']);a=read(p/'frames.csv')
        def zval(z):
            q=z[y:b,x:r];return med(q[(q>=.25)&(q<=.65)]*1000)
        with np.load(p/'selection.npz') as seed:z0=zval(seed['z_m'])
        d04.append(dict(trial=p.name,reason=m['reason'],selection_mm=z0,record_first10_mm=med([zval(f) for f in d[:10]]),first_similarity=round(float(a[0]['similarity']),3),roi=m['roi'],last_baseline_valid=[sum(bool(v[k+'_z_m']) for v in a[32:42]) for k in TAGS]))
    write('D04_baselines.csv',d04)
    def sheet(spec):
        pic=Image.new('RGB',(1248,len(spec)*273),'#142e43');dr=ImageDraw.Draw(pic)
        for j,(case,steps) in enumerate(spec):
            m=M[case];im,_=frames(S/m['trial_id'],m['frames'])
            for c,(num,label) in enumerate(steps):
                row=data[case][num-1];u=c*416;v=j*273
                pic.paste(Image.fromarray(im[num-1,:,:,::-1]),(u,v+42));dr.text((u+9,v+6),f'{case}   #{num}    '+label,fill='#f5fbff',font=font(19))
                for box,col in [(m['roi'],'#ffbf52'),(ast.literal_eval(row['V15.8_box']) if row['V15.8_box'] else None,'#00ffd0')]:
                    if box:
                        l,t,r,b=box;dr.rectangle((u+l,v+42+t,u+r-1,v+41+b),outline=col,width=2)
        return pic
    snapshots=sheet([('D02',[(20,'遮挡前'),(114,'位移复核通过'),(320,'片尾锁定')]),('D03',[(20,'遮挡前'),(113,'位移复核通过'),(268,'片尾锁定')]),('D04',[(20,'30 cm 初始选区'),(112,'整框相似度不足'),(142,'搜索超时')]),('D06',[(20,'遮挡前'),(123,'位移复核通过'),(304,'片尾锁定')])]);neg=sheet([('D08',[(20,'原物'),(141,'已超时'),(171,'末段外观已出现')]),('D09',[(20,'原物'),(138,'近物重新出现'),(140,'已超时')])]);
    timeline=Image.new('RGB',(1248,475),'white');d=ImageDraw.Draw(timeline);d.text((10,8),'D10    连续往返   /   V15.8 区域深度（毫米）',fill='#18364b',font=font(26));a=data['D10'];xx=lambda i:85+int(1100*float(a[i]['s'])/21);yy=lambda z:386-int((z-280)*2.1)
    d.rectangle((xx(42),68,xx(154),386),fill='#e2f3ef')
    for z in (280,300,320,340,360,380,400,420):
        d.line((84,yy(z),1185,yy(z)),fill='#cad8e1');d.text((36,yy(z)-10),str(z),font=font(17),fill='#234154')
    for i in range(0,22,2):d.text((80+int(1100*i/21),398),str(i),font=font(17),fill='#234154')
    d.text((1122,430),'时间 / 秒',font=font(16),fill='#234154');d.text((92,430),'浅绿：8 秒移动提示窗口；曲线为原始目标 Z，不是尺量真值。',font=font(18),fill='#386176')
    d.line([(xx(i),yy(float(r['V15.8_z_m'])*1000)) for i,r in enumerate(a)],width=4,fill='#007565')
    for i in (42,126,154,171):
        x=xx(i);z=float(a[i]['V15.8_z_m'])*1000;y=yy(z);d.ellipse((x-5,y-5,x+5,y+5),fill='#c54e32');d.text((x+7,y-7),f'{z:.0f} mm',font=font(17),fill='#9b3824')
    page=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Aurora S｜第一轮 D01–D10 实物复核</title><style>body{background:#eff4f6;margin:0;color:#17384b;font:16px/1.75 'Microsoft YaHei',sans-serif}main{max-width:1070px;background:white;padding:4vw;margin:auto}small,strong,a{color:#04655e}h1,h2{line-height:1.4}h2{margin-top:30px;padding-top:18px;border-top:1px solid #cadde5}aside{background:#fff3dc;padding:16px;border-left:5px solid #e39621}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:15px}th,td{text-align:left;padding:8px;border-bottom:1px solid #dbe2e7}th{background:#15364a;color:white}tr:nth-child(even){background:#f2f6fa}section{overflow:auto}img{width:100%;display:block;margin:15px auto 6px}figcaption{color:#466374}code{overflow-wrap:anywhere}@media print{main{padding:0}img,table{break-inside:avoid}}</style><main><small>AURORA S　/　V15.8-D.1　/　2026.12.24　/　PC 端三算法现场记录</small><h1>纸盒遮挡、替换与连续移动：第一轮复核</h1><p><strong>V15.8 在 6 次原物返回中有 5 次找回并保持到片尾，V15.6-C 和 V15.7 各 2 次。</strong>差异来自 D02、D03 和 D06。D04 由近至远时全部失败。D10 移动提示期间三版都没有失锁。</p><aside>实物采集完整不等于算法通过。D08、D09 替代物到位时搜索时间不足；D01 也有另一次独立的失败记录。暂不把本轮视为身份可靠性验收。</aside><h2>01　现场结果</h2><p>主轮为 16:51:47 起按顺序完成的一组 D01–D10，表中时间为会话记录当地时间（UTC+8）。下列为操作员确认之后的锁定帧数 / 总帧数，不含确认帧。D07–D09 预期为不锁定。最后一列是经过 D7 滤波后可用的距离候选帧数。</p>''']
    rows=[]
    for k in CASES:
        x=stats[k,'V15.8'];rows.append([k,CASES[k][0],*[stats[k,tag]['post_lock']+'/'+x['post_n'] for tag in TAGS],x['post_candidates']])
    page.extend([table('编号 设定动作 V15.6-C V15.7 V15.8 距离候选(新)',rows),'''<p>D01–D06 确认后共有 510 帧，V15.8 锁定 426 帧且有深度，输出 424 帧距离候选；两版对照均锁定 171 帧。V15.8 的 5 次有效恢复均未再次失锁。按所有 7 条完整原物返回记录计入较早 D01，V15.8 为 5/7，两版对照均为 2/7。没有独立逐帧身份真值，帧覆盖率不能当作身份准确率。</p>''',image(snapshots,'returns.png'),'''<figcaption>图 1　现场同视场原帧叠加初选框（橙）和 V15.8 实际输出框（绿），重合时绿色覆盖橙色。只有橙框时并非算法锁定。D04 与另外三组使用的初始选区大小明显不同。</figcaption><h2>02　恢复时机与 D04 失败原因</h2>'''])
    tab=[]
    for s in scenes[:6]:
        k=s['case'];r=stats[k,'V15.8'];q=data[k][int(r['restores'])-1] if r['restores'] else None
        tab.append([k,s['back'],r['restores'] or '未恢复',r['lock3_ms'] or '—',round(float(q['V15.8_z_m'])*1000,1) if q else '—',q['V15.8_scale'] if q and q['V15.8_scale'] else '—',r['ref_lock']+'/'+r['ref_n']])
    page.extend([table('场景 近物参考帧 恢复帧 确认耗时/ms 恢复深度/mm 复核尺度 锁定/参考后帧',tab),'''<p>参考帧：撤遮提示后原选区中 0.25–0.65 米深度覆盖连续 3 帧达 65% 的首帧；D04 因选框较大仅以 25% 作探索参考。延迟从该参考到连续 3 帧带深度锁定中的第三帧，按设备时钟计算。参考点受遮挡物及选区影响，不等于物理重现时刻。D02、D03、D06 经空间位移复核；D01 和 D05 走常规路径。表中的厘米数均为设定，未独立验证尺量距离或横移量。</p><p><strong>D04 有两种不同的失败。</strong>前三次选框时对应约 40 cm，开录时已经约 30 cm。工作台沿用原先冻结的模板，因此三版未能同时通过基线。第 4 次初始深度正确，进入了正式实验，但使用 43×41 像素大框。第 108–141 帧连续 34 帧进入整框复核，最高相关分数仅 0.589，低于 0.89 门槛，最终在第 142 帧超时。</p>''',table('D04试次 选区/像素 选框深度/mm 开录前10帧深度中位/mm 记录状态',[[a['trial'],str(a['roi'][2]-a['roi'][0])+'×'+str(a['roi'][3]-a['roi'][1]),round(a['selection_mm'],1),round(a['record_first10_mm'],1),a['reason']] for a in d04]),'''<p><strong>仅离线更换选框：</strong>维持原时间戳、录像、算法与阈值，比较原框及 7 个接近同中心的缩小选区。仅 20×18 在第 120 帧恢复，持续 214 帧，其中 203 帧有深度；另有一组因纹理不足无法初始化。该尺寸是事后筛选，不代表越小越好，也不能替代实测。</p>''',table('选区宽高 初始化 恢复帧 片尾连续锁定帧',[[str((box:=ast.literal_eval(r['roi']))[2]-box[0])+'×'+str(box[3]-box[1]),'纹理不足' if r['select_error'] else '成功',r['restores'] or '—',r['tail'] or '—'] for r in probe if r['case']=='D04']),'''<h2>03　移走与替换：未接管不等于主动拒绝</h2>''',image(neg,'replacement.png'),'''<figcaption>图 2　D08、D09 工作台原帧。橙框仅标记初始区域。末段外观由最后 14 帧中位图与原区域做相关匹配，不作为物体身份标签。</figcaption><p>V15.8 在 D07–D09 首次失锁后都没有重新锁定或输出距离候选。D07 空场参考后仍有 50 帧搜索。D08 第 141 帧已超时，第 169 帧才出现稳定近距覆盖。D09 第 138 帧出现近物，第 140 帧超时，只有 2 帧，不够连续 4 帧确认。用末段纹理相关度 ≥0.90 再核对，D08 和 D09 分别到第 171、141 帧才符合。</p><p>V15.7 在 D07、D09 分别重新给出 1、51 帧没有距离依据的框，均早于场景稳定参考，不能认定为锁到了替换物。另将后两段稳定替代物画面分别提前拼接到第 96、112 帧，保持后段帧间距。4 组离线拼接中 V15.8 和 C 均未接管，V15.7 有一组出现 40 帧纯图像锁定。拼接改变了时序，不计入现场成绩。</p><h2>04　D10：不遮挡连续运动</h2>''',image(timeline,'D10.png'),'''<figcaption>图 3　横轴为录制时间，纵轴为算法给出的光轴深度。第 127 帧约 298 mm，停止提示时约 364 mm，第 172 帧约 402 mm。回程超过了移动提示窗口。</figcaption><p>D10 记录为 MOVE_CUE → STOP_CUE，间隔 8 秒。动作阶段初始区近距覆盖最低 85.4%，三版均 112/112 帧锁定且有深度，110 帧有距离候选，整段均锁定 294/294。与持续 3 秒完全遮挡不符，按连续移动对照列示。如实际操作不同，应重新标注。</p><h2>05　审计范围与限制</h2><p>主轮共 2,921 帧，60 个事件，确认后观察 850 帧。D01–D09 遮挡提示间隔 3.000–3.031 秒，不代表实际遮挡精确持续 3 秒。保留较早的 D01（918 帧，V15.8 恢复 7 次又丢失 7 次，末态需重选）、手动中止 D02（1,537 帧）和 3 段准备失败 D04（各 43 帧）。15 段共 5,505 帧，全部按选框、原图、深度和时间戳回放，三版非计时输出与现场一致。没有改动算法或原始记录。</p><p>主轮场景平均输入 13.99–14.10 帧/秒，应用记录期间换帧跳过计数增量 0，最大帧间隔约 133.4 ms；不能据此声称传感器零丢帧。三算法同帧串行处理平均 7.21 ms，95 分位 29.12 ms，不含采集、界面、归档与控制，不等于端到端延迟。未进行水下、运动控制或长期稳定性验证。</p>''',f'<code>{S.name}</code><p>',' · '.join(f'<a href="{k}.csv">{v}</a>' for k,v in [('inventory','全部记录'),('summary','算法汇总'),('scenes','场景时刻'),('events','事件'),('transitions','状态变化'),('frames','逐帧数据'),('D04_baselines','D04 准备阶段'),('counterfactual','离线对照')]),'</p></main></html>'])
    (OUT/'report.html').write_text('\n'.join(page),'utf8');print('Saved',OUT,d04)
if __name__=='__main__':main()
