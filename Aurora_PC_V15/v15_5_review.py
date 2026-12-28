"""Recalculate V15.5 checks from frame logs. No live connection."""
from v15_5_probe import ROOT,np,json,csv,Counter,save_json,datetime
from PIL import Image,ImageDraw,ImageFont
import ast,itertools
BASE=ROOT/'results'/'v15_5'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def obj(path):return json.loads(path.read_text('utf-8'))

def group(folder):
    meta=obj(folder/'session.json');sel=obj(folder/'selection.json');summary=obj(folder/'stats.json')
    rows=read(folder/'frames.csv');n=len(rows);lo,hi=sel['band_m']
    ok=[r for r in rows if r['accepted']=='True']
    assert n==summary['n']==meta['aligned']-1 and len(ok)==summary['track']['in_band']
    assert all((r['accepted']=='True')==bool(r['box'] and r['track'] and lo<=float(r['track'])<=hi) for r in rows)
    assert all(not r['range_m'] for r in rows if r['accepted']!='True')
    assert np.all(np.diff([sel['ts_ns']]+[int(r['ts_ns']) for r in rows])>0)
    def center(box):x,y,r,b=box;return np.array([(x+r)/2,(y+b)/2])
    shift=[np.linalg.norm(center(ast.literal_eval(r['box']))-center(sel['roi'])) for r in rows if r['box']]
    streak=max((len(list(g)) for key,g in itertools.groupby(rows,lambda r:r['accepted']=='False') if key),default=0)
    med={k:float(np.median([float(r[k]) for r in ok])) if ok else None for k in ['track','range_m','az_deg','el_deg']}
    data=dict(id=folder.name,roi=sel['roi'],**{k:meta[k] for k in ['wall_s','arrival_fps','depth_frames','aligned','gap_ms_p50_p95_max','gaps_over_150ms']},**{k:v for k,v in summary.items() if k!='windows'},max_shift_px=max(shift,default=None),longest_rejected_frames=streak,medians=med)
    print(data)
    return data,rows


def plot(rows,out):
    im=Image.new('RGB',(1400,740),'#f7fafc');p=ImageDraw.Draw(im)
    def text(x,y,t,size=23,col='#14324a',bold=False):p.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size),fill=col)
    text(55,32,'Aurora S   /   现场纹理区域连续追踪',36,bold=True)
    text(55,94,'深度 Z（米）    蓝点：通过筛选的单帧读数     橙线：有框但深度未通过     红线：没有追踪框',23)
    tmax=max(float(r['sec']) for r in rows)
    z=[float(r['track']) for r in rows if r['accepted']=='True']
    if not z:return
    low,high=np.floor(min(z)*10-1)/10,np.ceil(max(z)*10+1)/10
    x=lambda t:130+1190*t/tmax
    y=lambda v:480-300*(v-low)/(high-low)
    for val in np.linspace(low,high,6):
        p.line((130,y(val),1320,y(val)),fill='#dbe5ed',width=2);text(52,y(val)-15,f'{val:.2f}',20)
    for t in range(0,int(tmax)+1,30):
        p.line((x(t),180,x(t),564),fill='#dbe5ed');text(x(t)-12,575,str(t),20)
    for r in rows:
        a=x(float(r['sec']))
        if r['accepted']=='True':
            b=y(float(r['track']));p.ellipse((a-1,b-1,a+1,b+1),fill='#187598')
        else:p.line((a,510,a,555),fill='#e39a28' if r['box'] else '#b8373f',width=2)
    text(48,513,'拒绝',21);text(1150,610,'设备时间（秒）',21)
    text(55,655,f'有效深度 {len(z)}/{len(rows)} 帧    |    中位数 {np.median(z):.3f} 米    |    未提供实测基准，读数波动不代表绝对误差。',24,bold=True)
    im.save(out/'timeline.png')


def run():
    out=BASE/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_review');out.mkdir()
    probe=sorted(BASE.glob('*_probe'))[-1];p=read(probe/'probe.csv'); good=[float(r['axis_z_m']) for r in p if r['axis_z_m']];pm=obj(probe/'session.json')
    brief,_=group(sorted(BASE.glob('*_track270'))[-1]);long,rows=group(sorted(BASE.glob('*_track300s'))[-1])
    save_json(out/'review.json',dict(short=brief,long=long));plot(rows,out)
    lines=['# V15.5｜Aurora S 实时取流与场景区域追踪','',f"设备 {pm['device']}，校正图和深度均为 416×224。设备经网络传输，PC 执行 V15.4 框选算法。无增强、无鱼类识别、无运动指令。",'',
    f"首轮 `{probe.name}`：深度与校正图同戳 {pm['aligned']}/{pm['depth_frames']} 帧；光轴点局部检查通过 {len(good)}/{len(p)}，其中 {sum(.25<=v<=3 for v in good)} 帧落入本轮实验窗。正数并不等于可用测距。",'',
    '## 现场结果','',f"短测首帧按纹理与深度选取 {brief['roi']}；长测在新会话按相同坐标重新初始化，之后都由跟踪器更新。不是用户指定物体，没有独立身份或距离真值。首帧不计入评价。",'',
    '| 统计项 | 短测 | 长测 |','|---|---:|---:|']
    def row(k,fn):lines.append('| '+k+' | '+' | '.join(str(fn(a)) for a in [brief,long])+' |')
    row('实际采样时间（秒）',lambda a:round(a['wall_s'],2));row('同戳校正图 / 深度帧',lambda a:f"{a['aligned']}/{a['depth_frames']}");row('PC 同戳到达频率（帧/秒）',lambda a:round(a['arrival_fps'],2))
    row('追踪输出框 / 评价帧',lambda a:f"{a['boxes']}/{a['n']}");row('有框时最大中心偏移（像素）',lambda a:a['max_shift_px'])
    for key,name in [('axis','光轴点'),('point','初始框中心固定点'),('fixed','固定区域九点'),('track','跟踪区域与空间复核')]:row(name+'通过帧数',lambda a:f"{a[key]['in_band']}/{a['n']}（{100*a[key]['in_band']/a['n']:.2f}%）")
    row('最长连续无可用距离（帧）',lambda a:a['longest_rejected_frames']);row('深度 Z 中位数（米）',lambda a:a['track'].get('median_m'));row('深度波动标准差（毫米）',lambda a:round(a['track']['std_mm'],2) if a['track']['in_band'] else '无');row('斜距中位数（米）',lambda a:a['medians']['range_m']);row('警戒状态',lambda a:a['zones']);row('跟踪与测距步骤 P95（毫秒）',lambda a:round(a['track_ms_p95'],2))
    lines+=['','![连续追踪深度与拒绝帧](timeline.png)','',f"长测未输出原因：{long['rejections']}。图中离散点为过筛深度，未输出时不沿用旧值。",'',
    '深度统计以 0.25～3.00 米为试验窗口，并非厂家量程。上述两组在原始算法之后按输出 Z 统计；新版交互工具则在九点采样前屏蔽窗外像素，结果不能混算。标准差只描述已接受读数的波动，拒绝帧另计。不能据此推断测距精度、正确锁定率、云台效果或水下性能。', '',
    '## 复核与下一步','',f"原始索引：`../{brief['id']}`、`../{long['id']}`。session.json 为时间戳统计，selection.json 记录初始框，frames.csv 为逐帧，stats.json 每 90 帧分窗，最后一窗可不足 90 帧。相邻窗口不是独立重复。",'',
    '先在空气中固定相机，镜头无遮挡。将有图案、不反光的平整纸盒放在画面中部，正面与相机平行。打开 04 实物追踪与测距，避开紫色区域和背景框住图案。点击标准距离采样。基准只填光心至平面的垂直距离（米），不确定则留空。每个距离采 90 帧，独立重新放置并重复 3 次。记录有效率、偏差和波动。', '',
    '随后单独进行缓慢横移、前后移动、短遮挡与相似物干扰。逐次确认是否回到原目标；未确认时不计为正确。隔玻璃、水箱、防水壳及浸水需独立验证，不能沿用空气精度。']
    (out/'现场验证.md').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig');print(out)
if __name__=='__main__':run()
