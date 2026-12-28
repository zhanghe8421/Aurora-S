"""Secondary evidence: fixed F-02 location, not a replacement for pre-registered scoring."""
from pathlib import Path
import csv,json,sys,itertools
import numpy as np,cv2 as cv
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent;p=root/'runs'/sys.argv[1];assert p.name.endswith('F06_LIVE')
out=root/'results/v15_5f/F06'/p.name;out.mkdir(exist_ok=True)
def first(ys,count):return next((i for i in range(len(ys)-count+1) if all(ys[i:i+count])),None)
summary=[];details=[];views=[]
for file in sorted(p.glob('occlusion_*/trial.json')):
    d=file.parent;info=json.loads(file.read_text('utf8'));plan=info['plan'];assert not plan['simulated']
    with (d/'events.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    with np.load(d/'raw.npz') as a:
        ts=a['ts_ns'];t=a['arrival_s'];ims=a['rgb'];z=a['z_m']
    assert len(rows)==len(ims)==len(z)==len(ts)==info['frames'] and all(int(r['ts_ns'])==s for r,s in zip(rows,ts))
    assert np.all(np.diff(ts)>0)
    g=np.array([cv.cvtColor(x,cv.COLOR_RGB2GRAY) if x.ndim==3 else x for x in ims]);g=g[:,54:76,208:232];z=z[:,54:76,208:232];pre=np.median(g[:12],axis=0).astype('uint8');s=np.array([cv.matchTemplate(im,pre,cv.TM_CCOEFF_NORMED)[0,0] for im in g]);cov=((z>=.25)&(z<=.60)).mean(axis=(1,2));lock=np.array([r['state']=='LOCK' for r in rows]);cand=np.array([bool(r['candidate_mm']) for r in rows]);
    o=first((t>2.5)&(t<=plan['release']+1.2)&(s<.55),2);v=first((np.arange(len(t))>o)&(s>=.9),3) if o is not None else None
    event=None;rec=None;confirmed=None;lost=None;low_out=None
    if v is not None:
        event=float((ts[v]-ts[o])*1e-9);lost=int(sum(~lock[o:v]));low_out=int(sum(cand[o:v]&(s[o:v]<.55)));j=first((np.arange(len(t))>=v)&lock&(s>=.9),3);k=first((np.arange(len(t))>=v)&lock&(s>=.9)&cand,3)
        if j is not None:rec=float((ts[j+2]-ts[v])*1e-9)
        if k is not None:confirmed=float((ts[k+2]-ts[v])*1e-9)
    r=dict(attempt=d.name,plan_s=plan['seconds'],result=info['result'],reason=plan.get('abort',''),frames=len(t),roi=str(plan['roi']),live_duration=info.get('observed_low_to_return_s'),live_lock=info.get('lock_confirmation_s'),live_depth=info.get('depth_confirmation_s'),min_texture=float(min(s)),min_coverage=float(min(cov)),fixed_patch_event_s=event,unlocked_during_event=lost,candidates_during_low_texture=low_out,lock_3frames_proxy_s=rec,depth_3frames_proxy_s=confirmed,unlocked_all=int(sum(~lock)),distance_valid=sum(bool(x['D0_mm']) for x in rows));summary.append(r);print(r)
    if 'abort' not in plan:
        j=int(np.argmin(np.where((t>=2.5)&(t<plan['release']+1.2),s,2)));views.append((len(summary),[(t[k],g[k],rows[k]['state']) for k in [10,j,min(j+3,len(t)-1),min(j+9,len(t)-1),len(t)-1]]))
    for j,rec0 in enumerate(rows):details.append(dict(attempt=d.name,frame=j+1,ts_ns=ts[j],s=t[j],ncc_fixed=s[j],coverage_fixed=cov[j],**{k:rec0[k] for k in ['state','D7_state','texture','candidate_mm']}))
for name,data in [('attempts',summary),('audit_frames',details)]:
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
img=Image.new('RGB',(1080,100+209*len(views)),'white');draw=ImageDraw.Draw(img);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19);draw.text((20,10),'F-06  实机局部图  /  固定像素区域 24 × 22，放大显示；不等同于正式评分选区',font=font,fill='#153a59')
for j,label in enumerate(['遮挡前','提示附近最低相似度','再过 3 帧','再过 9 帧','末帧']):draw.text((120+190*j,48),label,font=font,fill='#153a59')
for i,(num,seq) in enumerate(views):
    yy=89+i*209;draw.text((15,yy+55),f'尝试 {num}',font=font,fill='#153a59')
    for j,(t,g,st) in enumerate(seq):
        xx=120+j*190;img.paste(Image.fromarray(g).resize((168,154),Image.Resampling.NEAREST),(xx,yy));draw.text((xx,yy+162),f'{t:.2f}s   {st}',font=font,fill='#007762' if st=='LOCK' else '#b33c18')
img.save(out/'evidence.png');print('total',len(summary),len(details),out)
