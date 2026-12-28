"""Render overlays solely from archived frames and the verified paired replay."""
from pathlib import Path
import ast,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_14.evaluate import *
from v15_9.video import encode,font
from v15_12.videos import load,STATES
from PIL import Image, ImageDraw

def records(name):return list(v.records.rows(OUT/(name+'.csv')))
def table(head,rows):
    return '<div><table><tr>'+''.join('<th>'+x+'</th>' for x in head.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</table></div>'

def render(data,s):
    m,live,images,t,marks=load(ROOT/s['path']);models=[[q for q in data if q['method']==k and q['trial']==s['trial']] for k in [OLD,NEW]]
    for rr in models:assert len(rr)==len(live) and all(a['ts_ns']==b['ts_ns'] and a['frame']==b['frame'] for a,b in zip(rr,live))
    def draw(i,im):
        j=119+i;pic=Image.new('RGB',(1280,540),'#0c2332');d=ImageDraw.Draw(pic)
        d.text((20,10),f'E08  /  第一次往返     第 {j+1} 帧     {t[j]:.2f} s      同一原框 · 离线回放 · 约 1/3 速',font=font(23),fill='white')
        for n,rr in enumerate(models):
            left=16+632*n;q=rr[j];assisted=q['witness']=='assist';color=('#74d4ff' if assisted else '#65dfb5') if q['box'] else '#ffaf74'
            state='前景接续' if assisted else STATES[q['state']];z=f"{float(q['candidate'])/10:.1f} cm" if q['candidate'] else '距离暂缓'
            d.text((left,54),f"{q['method']}    {state}    {z}",font=font(22),fill=color)
            crop=Image.fromarray(im[5:117,130:332,::-1]).resize((606,336),Image.Resampling.NEAREST);pic.paste(crop,(left,96))
            if q['box']:
                x,y,r,b=ast.literal_eval(q['box']);d.rectangle((left+3*(x-130),96+3*(y-5),left+3*(r-130)-1,96+3*(b-5)-1),outline=color,width=3)
            else:d.rectangle((left,96,left+605,431),outline=color,width=3)
            for k,a in enumerate(rr[119:220]):
                c=('#74d4ff' if a['witness']=='assist' else '#65dfb5') if a['box'] else '#ffaf74'
                d.rectangle((left+k*6,453,left+k*6+5,469),fill=c)
            d.line((left+6*i+3,446,left+6*i+3,476),width=3,fill='white')
        d.text((18,490),'绿色：常规锁定　蓝色：备用前景接续　橙色：暂停　｜　距离为 D7 候选，不是控制指令。',fill='#c6daea',font=font(20))
        if j==167:pic.save(OUT/'frame168.png')
        return np.asarray(pic)[:,:,::-1].copy()
    return encode(OUT/'E08.mp4',(1280,540),round(100/(t[219]-t[119])/3,3),images[119:220],draw)

if __name__=='__main__':
    assert check()=={r['file']:r['sha256'] for r in records('versions')}
    mainrows=records('main');stress=records('stress');controls=records('controls');data=records('frames')
    assert len(stress)==148 and len(mainrows)==84 and len(data)==27730
    s=next(a for a in inputs() if a['key']=='E08' and a['n']==427);print(render(data,s))
    def count(rr,k):return sum(int(r[k]) for r in rr)
    def pick(rr,**kw):return [r for r in rr if all(r[k]==a for k,a in kw.items())]
    final=pick(mainrows,method=NEW);neg=pick(final,group='negative');ret=pick(final,group='return')
    assert [r['trial'] for r in final if int(r['changed'])]==[s['trial']]
    assert len(neg)==14 and not count(neg,'after_loss_lock') and not count(neg,'after_loss_can')
    fails=[r for r in controls if r['method']==NEW and r['case']!='real'];assert len(fails)==18 and not count(fails,'locks') and not count(fails,'candidates')
    html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>V15.14 · 前景接续实验</title><style>
body{font:16px/1.8 'Microsoft YaHei',sans-serif;background:#f4f7f8;color:#153447;max-width:1000px;margin:32px auto;padding:0 4%}h1,h2{line-height:1.4}h2{margin-top:2em;border-top:1px solid #c4d5df;padding-top:18px}b,a,small{color:#006661}a{display:inline-block;margin-right:14px;text-underline-offset:4px}div{overflow-x:auto}table{white-space:nowrap;border-collapse:collapse;width:100%;background:white}th,td{padding:7px 10px;text-align:left;border-bottom:1px solid #dbe6ea}th{background:#133850;color:white}aside{background:#e1f3ed;padding:16px 20px;border-left:5px solid #13806e}video{width:100%;height:auto;display:block;margin:14px 0}small{letter-spacing:1px}</style>
<small>AURORA S　/　V15.14　/　PC 离线开发集　2026-12-26</small><h1>纸盒前后往返：主模板失效时，前景能否接续？</h1>
<aside>第一次往返由 3 段中断降至 0 段，第二次保持全程锁定。两段均使用原来的人工选框，不是把框往右移。真实录像复用不是独立实测；锁定反映算法输出，不能代替身份真值。</aside>
<video controls muted preload=metadata poster=frame168.png src=E08.mp4></video><a href=E08.mp4>打开对照慢放 · 第 120–220 帧</a><a href=frame168.png>第 168 帧截图</a><a href=../v15_12/supplement_134514/report.html>原始实物复核</a>
<h2>01　操作窗口与距离输出</h2>"""
    html+=table('录像|算法|锁定帧|中断次数|允许输出距离|备用接续帧',[(('E01 静止' if a['key']=='E01' else 'E08 第一次' if a['trial']==s['trial'] else 'E08 第二次'),a['method'],a['action_lock']+'/'+a['action_n'],a['gaps'],a['action_can']+'/'+a['action_n'],a['action_assists']) for a in mainrows if a['key'] in ('E01','E08')])
    html+="""<p>按日志 ACTION 统计。第一次第 44–211 帧、第二次第 44–213 帧。旧版 V15.13 的 32 帧未锁定全部消除。新版有 34 帧使用备用区域，另有 5 帧 D7 暂缓输出距离，二者并非互斥。E08 第一次全部判为中心稳定，第二次全部判为弱跟随；本轮不检验强跟随或电机闭环。</p>
<h2>02　为什么不直接缩小手画框？</h2><p>框外围保留了身份复核信息，但也可能包含背景。新版保留原框，只在旧版因保留外围而退回手画框、且前景边界可靠时增加备用区域。按初始帧的深度覆盖、第三强象限纹理和区域大小排序，冻结最佳区域及其内层。两层单独检查至少 3 个象限的外观和深度，不把重叠证据重复加票。</p>
<p>对第一次往返，原框 47×61 像素，备用前景 36×36 像素。连续 3 帧主路径深度锁定后，主路径外观不足或仅能定位时才允许备用接续。逐帧重新匹配，检查投影尺度、位移、距离和竞争目标；不复制上帧框。进入搜索后，备用区域只能否决相似候选，不能直接恢复。仍需原有 4 帧确认及冷却检查。</p>
<h2>03　选框敏感性：每段 12 种偏差</h2>"""
    rows=[q for q in stress if q['key']=='E08' and q['variant']!='swap'];summ=[]
    for tag in [OLD,NEW]:
        sub=pick(rows,method=tag);n=count(sub,'action_n');lk=count(sub,'action_lock');assert len(sub)==24
        summ.append([tag,f'{lk}/{n}（{lk/n:.2%}）',sum(r['action_n']==r['action_lock'] for r in sub),sum(int(r['action_lock'])>=.95*int(r['action_n']) for r in sub),count(sub,'action_can')])
    html+=table('版本|重复回放锁定帧|全程锁定组 / 24|达到 95% 组 / 24|距离候选帧',summ)
    variants=[]
    for name,k,dx,dy,p in [*shifts(),('swap','',0,0,0)]:
        sub=pick(stress,key='E08',variant=name+str(k));assert len(sub)==4
        variants.append([dict(left='左移',right='右移',up='上移',down='下移',out='各边外扩',**{'in':'各边内缩'},swap='互换坐标')[name]+str(k)]+[q['action_lock'] for q in sub])
    html+=table('偏差 / px|第一次 13 /168|第一次 14 /168|第二次 13 /170|第二次 14 /170',variants)
    html+="""<p>互换坐标单列，不计入 24 组。第二次各边外扩 2 像素仅锁定 161/170（94.71%），未达到逐组 95% 的目标。首次中断原因为深度冲突。下移 4 像素仍有 8 帧未锁定。第一次左移 4 像素全片有 349 帧由备用区域接续，长期单一区域依赖仍需额外实物验证。</p>
<h2>04　其余场景与安全复核</h2>"""
    html+=f"<p>42 段共 13,865 帧，只有 E08 第一次出现逐帧输出变化。24 段原物返回均出现恢复，其中 {len(pick(ret,status='CONTINUOUS'))} 段恢复后未再断。14 段移走或替换均未在首次失锁后再锁定或输出距离；其中 {sum(float(q['post_search_s'])>=3 for q in neg)} 段确认后实际搜索至少 3 秒。负样本按历史对照设置 15 秒搜索，不是部署配置。</p>"
    html+="""<p>再对 E05、E06、E07、E09 各做 12 组扰动。两版结果相同：E05 后移 10/12、E06 前移 11/12、E09 其他物体 12/12 恢复后连续锁定，E07 替换 12/12 未重锁。E05 右移或下移 4 像素、E06 外扩 4 像素仍未恢复。</p>
<p>构造压力测试：从第 137、150、161 帧分别输入 15 次同一测试画面。替换片段、抹平纹理、深度缺失、深度冲突、图像与深度同时缺失、复制相邻目标共 18 组。早期版本在第 150 帧的双目标测试出现 11 帧锁定，补充恢复竞争复核后，18 组均无锁定及距离候选。这不是 18 次实物实验，亦不能排除无差别同款替换。</p>
<h2>05　模块对照与边界</h2><p>两段 E08 单独取消逐像素尺度细分，或改用最大合格前景，两次仍分别锁定 168、170 帧。当前证据支持备用前景接续的组合效果，不能证明更细尺度或质量排序单独有效。只有 4 条原始录像建立备用区，1 条实际使用，不宜向所有物体外推。尚未上线，不连接设备，不控制执行器。</p>"""
    for f,label in [('main','42 段对照'),('frames','逐帧输出'),('stress','选框偏差'),('ablation','模块对照'),('controls','构造压力测试'),('sources','来源'),('versions','版本清单')]:html+=f'<a href="{f}.csv">{label}</a>'
    (OUT/'report.html').write_text(html+'</html>',encoding='utf8');print(summ)
