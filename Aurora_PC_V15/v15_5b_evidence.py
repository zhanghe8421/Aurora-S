"""Deliver V15.5-B evidence with source time and frame indices. No live device required."""
from v15_5b_review import BASE,load,csv,np,sys
import cv2 as cv

def run(name):
    out=BASE/name; m=load(out/'protocol.json'); s=load(out/'audit.json')
    with (out/'frames.csv').open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
    with (out/'control.csv').open(encoding='utf-8-sig') as f:ctrl=list(csv.DictReader(f))
    assert len(r)-1==len(ctrl)==s['n'] and all(a['ts_ns']==b['ts_ns'] for a,b in zip(r[1:],ctrl))
    im=np.memmap(out/'rgb.u8',mode='r',dtype=np.uint8,shape=(len(r),*m['rgb_shape']))
    z=np.memmap(out/'z.f32',mode='r',dtype=np.float32,shape=(len(r),*m['z_shape']))
    assert s['n']>=270
    video=out/'near_3clips.mp4'; w=cv.VideoWriter(str(video),cv.VideoWriter_fourcc(*'mp4v'),14,(1248,456))
    if not w.isOpened():raise IOError('Cannot start encoder')
    try:
        for j,seg in enumerate(s['segments'],1):
            for i in range(int(seg['first'])-1,int(seg['last'])):
                row=r[i]; vs=z[i];block=im[i][:,:,::-1].copy();color=np.zeros_like(block)
                for lo,hi,bgr in [(0,.08,(152,82,136)),(.08,.12,(147,184,22)),(.12,.25,(67,161,230)),(.25,np.inf,(158,118,70))]:color[(vs>=lo)&(vs<hi)&(vs>0)]=bgr
                frame=np.full((456,1248,3),(43,31,18),np.uint8);frame[50:386]=cv.resize(np.hstack((block,color)),(1248,336))
                def label(x,y,t,c=(246,246,246),size=.68):cv.putText(frame,t,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,c,1,cv.LINE_AA)
                label(14,33,f"AURORA S    {j}/3    source #{i+1}    t={float(row['sec']):.2f} s")
                label(645,33,'Z (cm)',size=.62)
                for x,t,co in zip([752,868,984,1100],['<8','8-12','12-25','>=25'],[(152,82,136),(147,184,22),(67,161,230),(158,118,70)]):
                    cv.rectangle(frame,(x,15),(x+21,35),co,-1);label(x+28,33,t,size=.62)
                import json
                box=json.loads(row['box'])
                if box:
                    x,y,u,v=box
                    for delta in [0,624]:
                        cv.rectangle(frame,(delta+round(x*1.5),50+round(y*1.5)),(delta+round(u*1.5),50+round(v*1.5)),(110,255,120),2)
                        cv.drawMarker(frame,(delta+round((x+u)*.75),50+round((y+v)*.75)),(255,255,255),cv.MARKER_CROSS,14,2)
                def val(t):return f'{1000*float(t):.2f} mm' if t else '--'
                label(14,428,f"{row['state']}  /  {row['zone']}     Z: {val(row['track'])}    R: {val(row['range_m'])}",(141,255,162))
                label(645,428,f"V15.5 replay   (0.25-3.00 m)    Z: {val(ctrl[i-1]['z_m'])}",(93,211,255))
                w.write(frame)
    finally:w.release()
    cap=cv.VideoCapture(str(video));count=0
    while True:
        ok,b=cap.read()
        if not ok:break
        assert b.shape[:2]==(456,1248);count+=1
    cap.release();assert count==270
    n=s['n'];q=s['session']; t=s['track'];a=s['axis'];p=s['replay'];lo,hi=t['p05_p95']
    title='Aurora S 近距离纸盒静止测试｜V15.5-B'
    text=f'''# {title}

采集编号：{out.name}。设备 {q['device']}，PC 读取同时间戳校正图与深度图，416 × 224。用户估计纸盒在镜头前约 10 厘米，未提供精确量具读数。

![现场截图及时间曲线](paperbox.png)

## 采集与复核

- 以光轴附近的连续近深度区域作为候选，初始框像素坐标 {m['roi']}（左上、右下，右下不含）。没有使用鱼类检测器识别纸盒，不保证框覆盖整个物体。未逐帧人工标注，锁定率不等于正确率。
- 采集 {q['wall_s']:.2f} 秒，收到 {q['depth_frames']} 帧深度，{q['aligned']} 帧与校正图同戳。同步输入 {q['arrival_fps']:.2f} 帧/秒，最大相邻设备时间间隔 {q['gap_ms_p50_p95_max'][-1]:.2f} 毫秒。第 1 帧仅初始化，以下均为其余 {n} 帧。
- 在线分支：V15.4 TankFusion 原始深度输入，保留局部有效性、九点一致性及空间跳变检查。仅取消工作台额外的距离窗口，未按接近 10 厘米与否筛除输出。未修改正式工作台、固件或模型。
- 对照分支：同一批原始校正图、深度、初始框与时间戳离线回放，按原 V15.5 界面先屏蔽 0.25～3 米以外的深度，再执行追踪。不是另一次实时采集或界面性能测试。

|项目|实时诊断|原窗口回放|
|---|---:|---:|
|锁定帧|{s['states'].get('LOCK',0)}/{n}|{p['states'].get('LOCK',0)}/{n}|
|有目标深度的帧|{t['n']}/{n}|{p['valid']}/{n}|

追踪框不同的帧：{p['boxes_differ']}。回放深度原因统计：{p['reasons']}。实时状态：{s['states']}；区域等级：{s['zones']}。最大框中心偏移 {s['max_drift_px']:.2f} 像素。九点全部通过：{s['support9']} 帧。{s['no_rival']} 帧的 rival=-1 是未找到有效竞争峰的占位值，不能把对应差值当作身份置信度。

## 距离与方位（相对校正相机）

- 框内前向深度 Z 中位数 {t['median']*1000:.2f} 毫米；标准差 {t['sd']*1000:.2f} 毫米；第 5～95 百分位 {lo*1000:.2f}～{hi*1000:.2f} 毫米。光轴固定点另测中位数 {a['median']*1000:.2f} 毫米。
- 采样点斜距中位数 {s['range_m']['median']*1000:.2f} 毫米。水平角 {s['az_deg']['median']:+.2f}°（右正），俯仰角 {s['el_deg']['median']:+.2f}°（上正）。斜距是从光心到采样点的直线长度，和沿光轴的深度不同。角度对应框内采样点，不代表纸盒整体中心。

|同一场次片段（帧号）|有效帧|Z 中位数（毫米）|标准差（毫米）|
|---|---:|---:|---:|
'''
    for g in s['segments']:text+=f"|{g['first']}～{g['last']}|{g['n']}/90|{1000*g['median']:.2f}|{1000*g['sd']:.2f}|\n"
    text+='''
片段取自同一场次，非独立重复试验。视频 near_3clips.mp4 分别截取开头、中段和结尾，各 90 帧，以 14 帧/秒回放；画面内显示原帧号和设备相对时间。绿色框为追踪区域，右侧颜色按前向深度分区，不是身份识别结果。

## 结论边界

只评价该次静止场景的输出连续性与读数波动。没有精确距离真值，不计算绝对误差，不能据此认定官方近距量程、移动跟随、遮挡恢复、水下性能或机器人闭环达标。建议在同一高度移动至约 30 厘米，保持正面朝向镜头，再对照原窗口。

原始文件：protocol.json（参数和标定）、session.json（采集统计）、frames.csv（实时）、control.csv（同帧回放）、audit.json（复算）。rgb.u8 和 z.f32 为依帧号连续存储的原始 RGB 和单精度深度，形状见 protocol.json，帧号从 1 开始。
'''
    (out/'纸盒静止测试.md').write_text(text,encoding='utf-8-sig');print(video,count,'frames')
if __name__=='__main__':run(sys.argv[1])
