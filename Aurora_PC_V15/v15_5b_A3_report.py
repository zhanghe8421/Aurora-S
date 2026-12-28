from v15_5b_A3_review import BASE,load,csv,np,sys,Image
import base64,html

def run(name):
 root=BASE/name; old=BASE/'20261223_085848_195033_A2_30cm'; s=load(root/'audit.json');a=load(old/'audit.json');d=load(root/'drift.json');f=load(old/'drift.json');m=load(root/'protocol_reviewed.json');n=s['n'];z=s['track'];ses=s['session']
 assert n==s['states']['LOCK']==s['zones']['WEAK']==s['same_roi']==z['n']==s['replay']['valid'] and s['axis']['n']==0 and not s['replay']['different_depth'] and not s['replay']['boxes_differ']
 assert sum(i['n'] for i in s['minute'])==n and s['support9']==n-1 and s['supports']['8']==1
 md=[];web=['<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>40 厘米纸盒静止测试</title><style>body{margin:2em auto;max-width:960px;padding:0 4%;font:17px/1.68 Microsoft YaHei,sans-serif;color:#173849}h2{border-top:1px solid #cadfe3;padding-top:18px}img,table,video{width:100%}th,td{padding:8px;border-bottom:1px solid #c4dce1;text-align:left}th{background:#edf6f6}table{border-collapse:collapse;font-size:15px}h1{color:#09615c}a{color:#006d73}p{margin-bottom:1em}</style><body>']
 def para(t,h=0):
    tag=f'h{h}' if h else 'p';md.append('#'*h+' '+t if h else t);web.append(f'<{tag}>{html.escape(t)}</{tag}>')
 def pic(fn):
    with Image.open(root/fn) as im: im.verify()
    md.append(f'![实验图]({fn})');web.append('<img src="data:image/png;base64,'+base64.b64encode((root/fn).read_bytes()).decode()+'">')
 def table(headers,rows):
    arr=[headers]+rows;md.append('\n'.join('| '+' | '.join(map(str,row))+' |' for row in [headers,['---']*len(headers)]+rows));web.append('<table>')
    for j,r in enumerate(arr):
        tag='td' if j else 'th';web.append('<tr>'+''.join(f'<{tag}>{html.escape(str(x))}</{tag}>' for x in r)+'</tr>')
    web.append('</table>')
 para('静止纸盒的追踪与测距｜约 40 厘米',1)
 para('2026 年 12 月 23 日 10:10:15 启动 · Aurora S 2.1.1-rtm · 空气环境 · PC 端 V15.5-B')
 para(f'首帧初始化后，收到的 {n:,} 帧均保持锁定并输出距离。前向深度中位数为 {100*z["median"]:.2f} 厘米，至测点的直线距离中位数为 {100*s["range_m"]["median"]:.2f} 厘米。相对校正相机光轴，测点向左 {-s["az_deg"]["median"]:.2f}°、向上 {s["el_deg"]["median"]:.2f}°。纸盒放置距离为名义值，不作精度标定。')
 pic('paperbox.png')
 para(f'采集 {ses["wall_s"]:.2f} 秒，416 × 224 同时间戳校正图与深度图 {ses["aligned"]}/{ses["depth_frames"]} 对，平均 {ses["arrival_fps"]:.2f} 帧/秒。第 1910 帧与前帧间隔约 200 毫秒，为唯一超过 150 毫秒的间隔。锁定率只针对收到的帧。')
 para('选区与测距方法',2)
 para('先采集独立的 90 帧，在第 1、45、90 帧中根据画面位置、纹理及约 40 厘米的连续深度区域确定局部框 (203,48) 至 (227,76)，宽 24、高 28 像素。非文字识别，未独立核验选区身份。采用模板追踪，开启光流辅助和空间复核，不做图像增强。选区事先参考摆放距离，正式统计不按是否接近 40 厘米筛选。')
 para('固定光轴测点 (219,78) 在选框下方，所有评价帧均无有效距离。框内 9 个测点各检查周围 5 × 5 像素，4,220 帧九点均通过，另 1 帧通过八点。每帧均由中心点 (215,62) 给出距离。原工作台 25～300 厘米过滤范围同帧回放，选框和深度均无差异。固定点与框中心位置不同，不能据此证明九点法优于中心点。')
 para('与 30 厘米组对比：慢变化小，但相邻帧跳动较大',2)
 table(['指标（毫米）','30 厘米','40 厘米'],[[k,f'{x:.2f}',f'{y:.2f}'] for k,x,y in [('前向深度标准差',a['track']['sd']*1000,z['sd']*1000),('第 5 分钟减第 1 分钟中位数',f['points'][4]['change_mm'],d['points'][4]['change_mm']),('相邻帧绝对变化中位数',f['median_abs_step_mm'],d['median_abs_step_mm']),('相邻帧绝对变化第 95 百分位',f['p95_abs_step_mm'],d['p95_abs_step_mm'])]])
 table(['分钟','评价帧','深度中位数（毫米）','标准差（毫米）'],[[i,r['n'],f"{1000*r['median']:.2f}",f"{1000*r['sd']:.2f}"] for i,r in enumerate(s['minute'],1)])
 para('本组九点首尾分钟中位数的变化都在 1 毫米以内，但约 5% 的相邻帧前向读数变化超过 10.39 毫米。两次选取的区域和拍摄条件不同，不能把差异单独归因于距离。后续移动试验应同时看读数跳动和跟随延迟。')
 para('为什么目标静止也会判为弱跟随？',2);pic('guard_compare.png')
 para('两组跟踪框均未偏移。40 厘米组的选区中心纵坐标是 62，刚高于内框上沿 62.72；偏离比例 44.64% 达到 44% 阈值，框边偏离最大 57.14%，未达到强跟随的 82%。因此整段输出弱跟随，未观察到动态越界切换。没有驱动云台或机器人，不能推断回中效果。')
 para('复核与文件',2);para('原始 protocol.json 的覆盖率诊断上限误记为 0.36 米；实际采集使用 0.32～0.48 米。已从原始深度逐帧复算核对，修订说明见 protocol_reviewed.json。这个区间仅统计框内像素占比，不限制距离输出。原记录保留。')
 para('摘录取第 2–91、2067–2156、4133–4222 帧，各 90 帧。左侧为相机校正图，右侧为深度图。按需求取消 100 厘米和 150 厘米测试，后续优先进行近距离低速移动验证。')
 for fn in ['A3_40cm.mp4','frames.csv','sampling.csv','control.csv','drift.json','audit.json','protocol_reviewed.json']:
    assert (root/fn).is_file();md.append(f'[{fn}]({fn})');web.append(f'<a href="{fn}">{fn}</a>　')
 web.append('</body></html>');(root/'纸盒静止测试_40cm.md').write_text('\n\n'.join(md),'utf-8-sig');(root/'纸盒静止测试_40cm.html').write_text('\n'.join(web),'utf8');print(root)
if __name__=='__main__':run(sys.argv[1])
