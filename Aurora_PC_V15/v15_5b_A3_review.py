"""V15.5-B: replay the very same frames with the original workbench Z mask and audit the live run."""
import csv, json, sys, math, itertools
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
from v15_5b_capture import BASE,Config,TankFusion,np,save_json,geometry,depth_roi
from v15_5_console import filter_depth,LO,HI

def load(p):return json.loads(p.read_text(encoding='utf8'))
def summary(rs,k):
    a=np.array([float(r[k]) for r in rs if r[k]!=''])
    if not len(a):return dict(n=0)
    return dict(n=len(a),median=np.median(a),sd=np.std(a),p05_p95=np.percentile(a,[5,95]).tolist(),min=a.min(),max=a.max())

def chart(folder,rs,stats,im,z,meta):
    canvas=Image.new('RGB',(1410,946),'#f5f8fb');d=ImageDraw.Draw(canvas)
    def txt(x,y,text,sz=22,c='#193347',b=False,anchor='lt'):
        d.text((x,y),text,font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',sz),fill=c,anchor=anchor)
    txt(42,32,'Aurora S   /   纸盒 A3  静止测试（约 40 cm）',36,b=True)
    txt(1365,42,'实机采集  ·  PC 处理  /  V15.5-B',23,'#496876',anchor='rt')
    j=next((j for j,r in enumerate(rs) if r['track']),0); row=rs[j]; idx=int(row['frame'])-1
    txt(42,101,f'校正图  /  第 {idx+1} 帧，绿框为跟踪区域',22,b=True)
    txt(730,101,'同时间戳深度分布  /  伪彩色分区',22,b=True)
    h,w=z.shape[1:]; scale=1.5; vis=np.zeros((h,w,3),np.uint8);val=z[idx]; valid=np.isfinite(val)&(val>0)
    bands=[(0,.32,'#885298','<32 cm'),(.32,.48,'#16b893','32–48'),(.48,.60,'#e6a143','48–60'),(.60,np.inf,'#46769e','≥60')]
    for lo,hi,col,_ in bands:vis[valid&(val>=lo)&(val<hi)]=list(bytes.fromhex(col[1:]))
    for x0,a in [(42,im[idx]),(730,vis)]:
        canvas.paste(Image.fromarray(a).resize((624,336),Image.Resampling.NEAREST),(x0,143))
        def pt(u,v):return x0+round(u*scale),143+round(v*scale)
        box=json.loads(row['box'])
        if box:
            x,y,r,b=box
            d.rectangle([pt(x,y),pt(r,b)],outline='black',width=5);d.rectangle([pt(x,y),pt(r,b)],outline='#7aff87',width=3)
            m=depth_roi(val,meta['calibration'],box)
            for p in m.get('points',[]):
                u,v=pt(p['u'],p['v']);d.ellipse((u-4,v-4,u+4,v+4),fill='white' if p['status']=='in' else 'red',outline='black')
        _,_,cx,cy=geometry.validate(meta['calibration'],(h,w));u,v=pt(cx,cy)
        d.line((u-8,v,u+8,v),fill='yellow',width=3);d.line((u,v-8,u,v+8),fill='yellow',width=3)
    txt(42,501,'黄色十字：光轴位置     白点：通过一致性检查的测点',21)
    for i,(_,_,col,name) in enumerate(bands+[(0,0,'#000000','无效')]):
        x0=730+i*124;d.rectangle((x0,502,x0+18,520),fill=col);txt(x0+25,501,name,19)
    txt(42,558,'追踪区域的前向深度 Z（毫米）',23,b=True)
    ts=np.array([float(r['sec']) for r in rs]);vs=np.array([float(r['track'])*1000 if r['track'] else np.nan for r in rs]);good=np.isfinite(vs)
    if not good.any():return
    low=math.floor(np.nanmin(vs))-1;high=math.ceil(np.nanmax(vs))+1
    x=lambda t:120+1200*t/max(ts);y=lambda v:795-175*(v-low)/(high-low)
    for v in np.linspace(low,high,5):
        d.line((120,y(v),1320,y(v)),fill='#cbd8df',width=2);txt(106,y(v),f'{v:.1f}',18,anchor='rm')
    for t in np.linspace(0,max(ts),6):txt(x(t),810,f'{t:.0f} s',19,anchor='mt')
    for t,v in zip(ts,vs):
        if np.isfinite(v):d.ellipse((x(t)-1,y(v)-1,x(t)+1,y(v)+1),fill='#007a80')
        else:d.line((x(t),796,x(t),803),fill='#c33514',width=2)
    txt(42,858,f"有效输出 {good.sum()} / {len(rs)} 帧    |    深度中位数 {np.nanmedian(vs):.2f} 毫米    |    标准差 {np.nanstd(vs):.2f} 毫米",23,b=True)
    txt(42,901,'未提供精确基准，波动不是测距误差。颜色仅按读数分区，不表示目标类别或可信度。',20,'#536e80')
    canvas.save(folder/'paperbox.png')

def run(name):
    folder=BASE/name;meta=load(folder/'protocol.json'); ses=load(folder/'session.json')
    with (folder/'frames.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    n=len(rows);assert n==ses['aligned'] and rows[0]['state']=='INIT' and all(int(r['frame'])==i for i,r in enumerate(rows,1))
    ts=np.array([int(r['ts_ns']) for r in rows]);assert np.all(np.diff(ts)>0)
    def raw(filename,dt,shape):
        m=np.memmap(folder/filename,mode='r',dtype=dt);assert m.size==n*np.prod(shape);return m.reshape(n,*shape)
    im=raw('rgb.u8',np.uint8,meta['rgb_shape']);z=raw('z.f32',np.float32,meta['z_shape']);rs=rows[1:]
    cfg=Config(**meta['config']);roi=tuple(meta['roi']);c=meta['calibration'];assert meta['original_window']==[LO,HI]
    extra=[];tr=TankFusion();ctrl=[];drift=[];boxdiff=0
    def center(box):return ((box[0]+box[2])/2,(box[1]+box[3])/2)
    try:
        for i,r in enumerate(rows):
            a=tr.step((int(ts[i]),im[i],filter_depth(z[i]),c),cfg)
            if i==0:tr.select(a,roi);continue
            box=json.loads(r['box']);m=a.m
            probe=dict(frame=i+1,ts_ns=int(ts[i]),axis_m=r['axis'],center_m='',reported_m=r['track'],median_m='',accepted_points=0)
            if box:
                center_m=geometry.measure(z[i],c,tuple(round(v) for v in center(box)))
                if center_m['valid']:probe['center_m']=center_m['z_m']
                raw=depth_roi(z[i],c,box)
                if raw['valid'] and r['track']:
                    assert abs(raw['z_m']-float(r['track']))<1e-8
                    pts=[q['z'] for q in raw['points'] if q['status']=='in']
                    probe.update(median_m=np.median(pts),accepted_points=len(pts))
            extra.append(probe)
            if box:drift.append(math.dist(center(box),center(roi)))
            if (list(a.box) if a.box else None)!=box:boxdiff+=1
            ctrl.append(dict(frame=i+1,ts_ns=int(ts[i]),state=a.state,box=json.dumps(a.box),zone=a.zone,z_m=m.get('z_m') if m['valid'] and a.box else '',reason=m.get('reason','')))
            if i%500==0:print('replay',i,flush=True)
    finally:tr.close()
    with (folder/'control.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(ctrl[0]));w.writeheader();w.writerows(ctrl)
    result=dict(n=len(rs),session={k:ses[k] for k in ('device','wall_s','aligned','depth_frames','arrival_fps','gap_ms_p50_p95_max','gaps_over_150ms')},states=Counter(r['state'] for r in rs),zones=Counter(r['zone'] for r in rs),methods=Counter(r['method'] for r in rs),boxes=len(drift),max_drift_px=max(drift,default=None),same_roi=sum(json.loads(r['box'])==list(roi) for r in rs),support9=sum(r['support']=='9' for r in rs),no_rival=sum(r['rival']=='-1.0' for r in rs),max_unlocked=max((len(list(g)) for k,g in itertools.groupby(rs,key=lambda r:r['state']!='LOCK') if k),default=0),replay=dict(states=Counter(r['state'] for r in ctrl),valid=sum(r['z_m']!='' for r in ctrl),reasons=Counter(r['reason'] for r in ctrl),boxes_differ=boxdiff))
    for k in ['track','axis','fixed','range_m','az_deg','el_deg','score','coverage_32to48cm','inliers']:result[k]=summary(rs,k)
    result['segments']=[dict(first=g[0]['frame'],last=g[-1]['frame'],**summary(g,'track')) for g in (rs[:90],rs[len(rs)//2-45:len(rs)//2+45],rs[-90:])]
    with (folder/'sampling.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(extra[0]));w.writeheader();w.writerows(extra)
    result['sampling']={k:summary(extra,k) for k in ['axis_m','center_m','reported_m','median_m']}
    result['replay'].update(z=summary(ctrl,'z_m'),different_depth=sum(r['track']!=q['z_m'] and (not r['track'] or q['z_m']=='' or abs(float(r['track'])-q['z_m'])>1e-8) for r,q in zip(rs,ctrl)))
    result['lost_events']=sum(k for k,g in itertools.groupby(rs,key=lambda r:r['state']!='LOCK'))
    result['supports']=Counter(r['support'] for r in rs)
    result['minute']=[summary([r for r in rs if min(4,int(float(r['sec'])//60))==j],'track') for j in range(5)]
    save_json(folder/'audit.json',result);print(result,flush=True);chart(folder,rs,result,im,z,meta)
if __name__=='__main__':run(sys.argv[1])
