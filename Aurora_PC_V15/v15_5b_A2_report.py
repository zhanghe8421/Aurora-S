"""Render A2 evidence from the audited log, without a new capture."""
from v15_5b_A2_review import BASE,load,np,sys,Image,ImageDraw,ImageFont

def run(name):
    root=BASE/name;s=load(root/'audit.json');d=load(root/'drift.json');m=load(root/'protocol.json');a=load(BASE/'20261222_172106_845202_near'/'audit.json')
    n=s['n'];z=s['track'];ses=s['session'];q=s['sampling'];p=s['replay'];mins=s['minute'];pts=d['points'];delta=[v['change_mm'] for v in pts]
    assert s['same_roi']==s['states']['LOCK']==s['zones']['CENTER']==z['n']==p['valid']==n and not p['different_depth'] and not p['boxes_differ']
    assert len(d['partial'])==n-s['support9']==4 and max(delta)<0 and m['reference_m'] is None
    image=Image.new('RGB',(1280,706),'#f4f7fa');draw=ImageDraw.Draw(image)
    def text(x,y,t,size=21,bold=False,color='#163446',anchor='lt'):
        f=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
        box=draw.textbbox((x,y),t,font=f,anchor=anchor);assert box[2]<1280 and box[3]<706,(box,t)
        draw.text((x,y),t,font=f,anchor=anchor,fill=color)
    text(38,28,'30 厘米静止测试  /  九个测点的读数都变小了吗？',34,True)
    text(40,94,'第 2 帧局部放大  ·  绿框为跟踪区域',22,True)
    text(663,94,'第 5 分钟减第 1 分钟  ·  深度中位数变化（毫米）',22,True)
    rgb=np.memmap(root/'rgb.u8',mode='r',dtype=np.uint8,shape=(n+1,*m['rgb_shape']))
    image.paste(Image.fromarray(rgb[1,40:92,186:266]).resize((560,364),Image.Resampling.NEAREST),(40,140))
    def xy(x,y):return (40+7*(x-186)+3,140+7*(y-40)+3)
    draw.rectangle((xy(208,54),xy(244,78)),outline='#51fa87',width=3)
    for r in pts:
        x,y=r['x'],r['y'];u,v=xy(x,y);draw.ellipse((u-6,v-6,u+6,v+6),fill='white',outline='black',width=2)
        X=663+193*((x-217)//9);Y=140+123*((y-60)//6);val=r['change_mm']
        draw.rounded_rectangle((X,Y,X+184,Y+115),radius=8,fill='#d4e9ed' if val>-6 else '#80c8cc' if val>-13 else '#136670')
        text(X+92,Y+56,f'{val:+.2f}',30,True,'#163446' if val>-13 else 'white','mm')
    u,v=xy(219,78);draw.line((u-12,v,u+12,v),fill='yellow',width=3);draw.line((u,v-12,u,v+12),fill='yellow',width=3)
    text(40,529,'白点：框内测点     黄十字：固定光轴测点',21)
    text(663,529,'位置与左图对应。负值表示第 5 分钟读数更小。',21)
    text(40,593,'中心点每分钟的深度中位数（毫米）',23,True)
    text(40,648,'    →    '.join(f"{v['median']*1000:.2f}" for v in mins),25,True,'#116671')
    text(757,644,'未独立测量物体位移，不能据此判定原因。',21)
    image.save(root/'points.png')
    for fn in ['paperbox.png','points.png']:
        with Image.open(root/fn) as f:f.verify()
    def table(head,rows):
        return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [head,['---']*len(head),*rows])
    def line(label,row):return [label,row['n'],f"{100*row['n']/n:.2f}%",f"{row['median']*1000:.2f}",f"{row['sd']*1000:.2f}"]
    def diff(row):return [row['n'],f"{row['median']*1000:.2f}",f"{row['sd']*1000:.2f}"]
    def trial(label,r):return [label,r['n'],r['states']['LOCK'],*diff(r['track'])[1:],r['replay']['valid']]
    textout=f'''# Aurora S 实物静止追踪记录｜A2 约 30 厘米

2026-12-23 08:58:48 启动（本机时间）｜空气中纸盒｜设备 {ses['device']}｜PC 端 V15.5-B 诊断采集

**结果：** 除第 1 帧初始化外，其余 {n} 帧均锁定选区且有深度输出。前向深度中位数 {z['median']*100:.2f} 厘米，斜距中位数 {s['range_m']['median']*100:.2f} 厘米。第 5 分钟的前向深度中位数比第 1 分钟低 {-pts[4]['change_mm']:.2f} 毫米。无独立距离基准，不能据此给出绝对误差。

![图 1 实机校正图、同帧深度图及全程深度](paperbox.png)

## 采集与目标选择

- 共 {ses['wall_s']:.3f} 秒，416 × 224 校正图和深度同时间戳配对 {ses['aligned']}/{ses['depth_frames']}，到达速率 {ses['arrival_fps']:.2f} 帧/秒。第 566、618 帧与前一帧分别相隔约 400、200 毫秒。统计只涵盖收到的帧，不代表间隙内也能跟踪。
- 用户放置带字纸盒。先在独立 90 帧探测中结合约 30 厘米深度、连通区域及纹理选定局部，左上 (208,54)，大小 36 × 24 像素。并非文字识别或整盒检测；选区是否在目标正面须对照图 1 确认。估计距离参与选区，不能当作盲测。
- 关闭增强，启用模板、光流辅助及空间检查。{n} 帧均由模板输出，跟踪框最大偏移 {s['max_drift_px']:.0f} 像素，失锁 {s['lost_events']} 次。均为 CENTER（中心稳定），未测试强弱切换、遮挡恢复、机器人动作或水下性能。
- 选区中心相对光轴向右 {s['az_deg']['median']:.2f}°、向上 {s['el_deg']['median']:.2f}°。前向深度沿相机朝向计算，斜距为相机到测点的直线距离。中间 90% 的前向深度为 {z['p05_p95'][0]*1000:.2f}～{z['p05_p95'][1]*1000:.2f} 毫米。

## 同一批画面，不同测点

{table(['方式','有效帧','有效率','中位数（毫米）','标准差（毫米）'],[line(label,q[k]) for label,k in [('固定光轴 (219,78)','axis_m'),('跟踪框中心 (226,66)','center_m'),('九点检查后实际输出','reported_m'),('通过检查的点取中位数（离线）','median_m')]])}

每点先检查周围 5 × 5 像素，九点通过同一深度层检查后，正式输出离框中心最近的可信测点。{s['support9']} 帧九点全部通过，另 4 帧剔除左下角一点。中心点每帧可用，因此正式输出与中心点一致。固定光轴位于选框下沿附近，偶尔可用的读数不一定属于纸盒。本轮能说明选点位置重要，不能证明九点法优于中心点。

![图 2 九点前后变化](points.png)

{table(['分钟','帧数','前向深度中位数（毫米）','标准差（毫米）'],[[i,*diff(v)] for i,v in enumerate(mins,1)])}

相邻帧读数变化绝对值的中位数为 {d['median_abs_step_mm']:.2f} 毫米，95 分位为 {d['p95_abs_step_mm']:.2f} 毫米。但九点第 5 分钟相对第 1 分钟均下降，降幅 {-max(delta):.2f}～{-min(delta):.2f} 毫米，右下点变化最大。单帧变化小不代表长期不变。建议固定相机和纸盒、记录测量起点及光照，重测 30 厘米，再比较 50 厘米；目前无法区分物体微动、成像变化或深度估计变化。

## 距离窗口与录像索引

{table(['场次','评价帧','锁定帧','深度中位数（毫米）','标准差（毫米）','旧版 25～300 厘米窗口有效帧'],[trial('A1 约 10 厘米',a),trial('A2 约 30 厘米',s)])}

A2 原始深度与原工作台距离窗同帧重放的框、读数均一致；A1 的距离则被下限过滤。两组取景和选区不同，并非算法优劣对照。未修改原工作台。

[录像摘录](A2_30cm.mp4) 按 14 帧/秒编码，左为校正画面，右为深度伪彩色，非第二路原图。以下各取 90 帧，不等同于上表按分钟统计。

{table(['区段','帧号','帧数','中位数（毫米）','标准差（毫米）'],[[k,v['first']+'–'+v['last'],*diff(v)] for k,v in zip(['开始','中间','结束'],s['segments'])])}

数据来源：[配置](protocol.json) · [采集](session.json) · [逐帧记录](frames.csv) · [采样对比](sampling.csv) · [旧版回放](control.csv) · [汇总](audit.json) · [九点复核](drift.json) · [A1](../20261222_172106_845202_near/audit.json)。原始图像与深度按帧存于 rgb.u8 和 z.f32。
'''
    (root/'纸盒静止测试_30cm.md').write_text(textout,encoding='utf-8-sig');print(root);print(textout[:280])
if __name__=='__main__':run(sys.argv[1])
