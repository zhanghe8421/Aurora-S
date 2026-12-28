"""Audited F-02 evaluation. No gap filling. Separate tracking and fixed-region diagnostics."""
import math
import numpy as np,cv2 as cv,csv,json,sys,base64
from collections import Counter
from pathlib import Path
from datetime import datetime
from PIL import Image,ImageDraw,ImageFont
from v15_5d.stabilizer import Stabilizer
root=Path(__file__).resolve().parent
D=root/'results/v15_5f'/sys.argv[1]
def read(p):return json.loads(p.read_text('utf-8-sig'))
def csvrows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def med(v):return float(np.nanmedian(v)) if np.isfinite(v).any() else None
stats=[];windows=[];traces=[];audit=[];streams=[];prev=None;methods=['D0','D3','D7']
base=root/'runs/20261223_161530_606675_V155F_F01_40cm';cfg=read(base/'F01.json');cal=read(base/'session.json')['calibration']
for i in (1,2,3):
    info=read(D/f'round{i}.json');p=root/'runs'/info['run'];ses=read(p/'session.json');assert info['complete'] and info['worker_done'] and info['reader_done'] and not info['error'];assert info['config']==cfg['config'] and info['roi']==cfg['roi']
    if prev:assert datetime.fromisoformat(info['wall_start'])>datetime.fromisoformat(prev['wall_end'])
    prev=info;rows=csvrows(p/'comparison.csv');frm=csvrows(p/'frames.csv');assert len(rows)==ses['counts']['processed'] and [r['ts_ns'] for r in rows]==[r['ts_ns'] for r in frm]
    a=np.load(p/'fixed_roi.npz');mapping={int(t):k for k,t in enumerate(a['ts_ns'])};assert len(mapping)==len(a['ts_ns'])==ses['counts']['received']
    sim=a['ncc'];z=a['z_m'];gray=a['gray'];t0,t1=info['start_ts'],info['end_ts'];assert t1-t0>=60000000000
    saved=0;maxerr=0.;segment=None;peakloc=[];ref=cv.imread(str(root/'results/v15_5'/info['probe']/'frame_90.png'),0)[54:76,208:232]
    for r,f in zip(rows,frm):
        ts=int(r['ts_ns']);assert ts in mapping
        if r['raw_file']:
            with np.load(p/r['raw_file']) as b:
                assert int(b['ts_ns'])==ts and np.array_equal(b['z_m'][54:76,208:232],z[mapping[ts]],equal_nan=True);saved+=1
                im=b['rgb'];g=cv.cvtColor(im,cv.COLOR_RGB2GRAY) if im.ndim==3 else im
                score=cv.matchTemplate(g,ref,cv.TM_CCOEFF_NORMED);_,mx,_,loc=cv.minMaxLoc(score);peakloc.append(loc)
        if segment!=r['segment']:filters=[Stabilizer(m) for m in methods];segment=r['segment']
        ok=r['state']=='LOCK' and f['valid']=='1';input_z=float(f['z_m'])*1000 if ok else None
        for m,flt in zip(methods,filters):
            v=flt.update(ts/1e9,input_z,json.loads(r['box']),r['state']=='LOCK',int(r['support'] or 0),segment)
            assert bool(r[m+'_mm'])==(v.mm is not None)
            if v.mm is not None:maxerr=max(maxerr,abs(float(r[m+'_mm'])-v.mm))
        assert r['D7_state']==v.state and bool(r['D7_candidate_mm'])==(v.state=='OUTPUT')
        if not ok:assert not any(r[m+'_mm'] for m in methods)
    assert maxerr<1e-6
    R=[r for r in rows if t0<=int(r['ts_ns'])<=t1];ts=np.array([int(r['ts_ns']) for r in R]);assert ts[0]==t0 and ts[-1]==t1 and np.all(np.diff(ts)>0)
    t=(ts-t0)/1e9;ix=[mapping[k] for k in ts];n=len(R);Z={m:np.array([float(r[m+'_mm'] or 'nan') for r in R]) for m in methods};states=Counter(r['state'] for r in R);d7=Counter(r['D7_state'] for r in R)
    center=z[ix,9:14,10:15];cov=((center>=.25)&(center<=3)).mean(axis=(1,2));ncc=sim[ix];g=gray[ix];streams.append((t,Z,ncc,cov,g))
    audit.append(dict(round=i,run=p.name,start=info['wall_start_eval'],end=info['wall_end'],seconds=t[-1],frames=n,fps=(n-1)/t[-1],gap_ms=np.max(np.diff(t))*1000,skipped=ses['counts'].get('skipped',0),same_cal=ses['calibration']==cal,saved=saved,max_replay_error=maxerr,states=dict(states),D7=dict(d7),min_ncc=ncc.min(),peak_xy=Counter(peakloc).most_common(1),support9=sum(r['support']=='9' for r in R),first_loss_s=next((tt for tt,r in zip(t,R) if r['state']!='LOCK'),None),no_output=int(np.isnan(Z['D0']).sum())))
    print(audit[-1]);print('invalid reasons',Counter(f['reason'] for f in frm if int(f['ts_ns'])>=t0 and f['valid']=='0'))
    for m,vs in Z.items():
        step=np.abs(np.diff(vs));valid=np.isfinite(vs);fst=vs[t<10];lst=vs[t>=50];st=med(fst);en=med(lst)
        result=dict(round=i,method=m,frames=n,valid=int(valid.sum()),first_mm=vs[0],first10_n=int(np.isfinite(fst).sum()),first10=st,last10_n=int(np.isfinite(lst).sum()),last10=en,change=en-st if st is not None and en is not None else None,median=med(vs),sd=np.nanstd(vs),pairs=int(np.isfinite(step).sum()),jumps=int((step>10).sum()),max_jump=np.nanmax(step));stats.append(result);print(result)
        for k in range(6):
            mask=(t>=10*k)&((t<10*(k+1)) if k<5 else True);v=vs[mask];windows.append(dict(round=i,method=m,start_s=k*10,n=len(v),valid=int(np.isfinite(v).sum()),median_mm=med(v)))
    for j,r in enumerate(R):traces.append(dict(round=i,frame=j+1,ts_ns=ts[j],elapsed_s=t[j],track=r['state'],box=r['box'],D0_mm=r['D0_mm'],D3_mm=r['D3_mm'],D7_mm=r['D7_mm'],D7_state=r['D7_state'],candidate_mm=r['D7_candidate_mm'],ncc=ncc[j],fixed_center_coverage=cov[j]))
write('metrics.csv',stats);write('windows.csv',windows);write('traces.csv',traces);(D/'verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,default=lambda x:x.item()),'utf8')
img=Image.new('RGB',(1450,1060),'white');draw=ImageDraw.Draw(img);ink='#17364d';muted='#4a6375';colors=['#8794a5','#bd5913','#007267']
def txt(x,y,s,sz=21,color=ink,a='lm',bold=False):
    draw.text((x,y),s,fill=color,anchor=a,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',sz))
txt(40,44,'F-02    |    40 cm 固定纸盒 · 三次 SDK 连接',34,ink,bold=True)
for j,m in enumerate(['D0 原始','D3 卡尔曼','D7 自适应']):
    x=858+185*j;draw.line((x,45,x+40,45),fill=colors[j],width=5);txt(x+50,45,m,20,colors[j])
txt(43,96,'光轴深度 Z（mm）    /    三轮统一纵轴    /    空白表示没有有效距离，不补值',23,muted)
allz=np.concatenate([z for _,series,*_ in streams for z in series.values()]);low=min(400,math.floor(np.nanmin(allz)/10)*10);high=max(410,math.ceil(np.nanmax(allz)/10)*10);Xf=lambda s:124+min(60,s)*21
for j,(t,Z,ncc,cov,g) in enumerate(streams):
    y=180+j*282;Yf=lambda z:y+191-191*(z-low)/(high-low);s=stats[3*j]
    txt(45,y-32,f"第 {j+1} 轮   ·   有效距离 {s['valid']} / {s['frames']} 帧",23,ink,bold=True)
    for v in range(low,high+1,10 if high-low<=80 else 20):
        yy=Yf(v);draw.line((124,yy,1384,yy),fill='#dae3eb',width=2);txt(109,yy,str(v),17,muted,'rm')
    for v in range(0,61,10):txt(Xf(v),y+213,str(v)+' s',18,muted,'mm')
    for m,col in zip(methods,colors):
        chain=[]
        for tt,z in zip(t,Z[m]):
            if np.isfinite(z):chain.append((Xf(tt),Yf(z)))
            else:
                if len(chain)>1:draw.line(chain,fill=col,width=3)
                chain=[]
        if len(chain)>1:draw.line(chain,fill=col,width=3)
    if j==0:
        txt(990,y+81,'约 20 秒后失锁，未恢复目标距离',24,'#a5441e','mm',True)
        txt(990,y+118,'设备仍在采集，不能用固定像素读数代替纸盒测距',19,muted,'mm')
txt(45,1023,'横轴：从首次锁定并获得有效距离起算。每次重新初始化追踪与滤波，未重启设备。',21,muted)
img.save(D/'comparison.png');Image.open(D/'comparison.png').verify()
fixed=[]
for i,entry in enumerate(audit):
    t,Z,ncc,cov,g=streams[i]
    for start,stop in [(0,10),(15,19),(20,22),(30,40),(50,60)]:
        ix=(t>=start)&(t<stop);r=dict(round=i+1,start_s=start,end_s=stop,frames=int(ix.sum()),mean_coverage=cov[ix].mean(),ncc_med=med(ncc[ix]));fixed.append(r);print('fixed:',r)
write('fixed_pixel_diagnostic.csv',fixed)
patch=Image.new('RGB',(1400,344),'white');draw=ImageDraw.Draw(patch);txt(42,38,'第 1 轮   /   固定 24 × 22 像素选区，按时间排列',28,ink,bold=True);t,Z,ncc,cov,g=streams[0]
for j,sec in enumerate([18,19.8,20.3,21.4,22.4,26]):
    ix=int(np.argmin(abs(t-sec)));xx=40+j*226
    patch.paste(Image.fromarray(g[ix]).resize((192,176),Image.Resampling.NEAREST),(xx,80));txt(xx+96,280,f'{t[ix]:.2f} 秒',20,ink,'mm');txt(xx+96,313,('有读数' if np.isfinite(Z['D0'][ix]) else '无目标距离'),19,colors[2] if np.isfinite(Z['D0'][ix]) else '#ad411a','mm')
patch.save(D/'roi_sequence.png');Image.open(D/'roi_sequence.png').verify()
