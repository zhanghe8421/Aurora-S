"""Read-only audit of the first hardware round. All output is written to results."""
from pathlib import Path
import base64,sys,os,csv,json,warnings
import numpy as np,cv2 as cv
from video import ROOT,load,read,Overlay
sys.path.insert(0,str(ROOT))
from v15_9.protocol import TAGS,versions,check_row,summarize
from v15_9.check_recorded import replay
S=ROOT/'runs/20261225_085742_988368_2e661895a7_V159_LIVE'
O=ROOT/'results/v15_9/round_085742';O.mkdir(exist_ok=True,parents=True)
paths=sorted((p for p in S.glob('D*/trial.json') if read(p)['created'][:19]<='2026-12-25T09:22:46'),key=lambda f:read(f)['created'])
assert len(paths)==8

def csvout(file,items):
    with (O/file).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for item in items for k in item)));w.writeheader();w.writerows(items)

def decode(p,meta,rows,ims,t,marks):
    v=p/'video';manifest=read(v/'video.json');n=len(rows)
    with (v/'index.csv').open(encoding='utf-8-sig') as f:idx=list(csv.DictReader(f))
    assert len(idx)==n and manifest['trial']==p.name and manifest['simulated']==False
    assert all(a['frame']==b['frame'] and a['ts_ns']==b['ts_ns'] and a['phase']==b['phase'] and a['event']==marks.get(i+1,'') for i,(a,b) in enumerate(zip(idx,rows)))
    overlay=Overlay(meta,ims.shape[1:],n,marks);errors=[]
    for name in ['original','review']:
        cap=cv.VideoCapture(str(v/(name+'.mp4')),cv.CAP_FFMPEG);assert cap.isOpened()
        mae=[]
        try:
            for i,frame in enumerate(ims):
                ok,im=cap.read();assert ok
                ref=frame if name=='original' else overlay.draw(frame,rows[i],t[i])
                assert im.shape==ref.shape
                mae.append(float(cv.absdiff(im,ref).mean()))
            assert not cap.read()[0]
        finally:cap.release()
        errors.append(round(max(mae),3))
    return errors

def first(mask,start):
    hit=np.flatnonzero(np.convolve(mask.astype(int),np.ones(3,dtype=int),'valid')==3)
    return int(hit[hit>=start][0])

def num(x):return round(float(x),4) if np.isfinite(x) else None

def tile(im,frame,caption):
    src=base64.b64encode(cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,94])[1]).decode()
    return f'<figure><img src="data:image/jpeg;base64,{src}"><figcaption>第 {frame} 帧 · {caption}</figcaption></figure>'

stats=[];attempts=[];evidence=[];panels=[];traces=[];records=[]
for order,f in enumerate(paths):
    p=f.parent;m,rows,ims,t,marks=load(p);n=len(rows);confirm=m['confirmation_frame'];case=m['case'];tag=['准备 1','准备 2','准备 3','D04-1','D04-2','D04-3','D08','D09'][order]
    assert m['versions']==versions() and not m['simulated'] and not m['control'] and m['planned_s']==3 and m['algorithms']==read(S/'session.json')['algorithms']
    assert (p/'depth.f32').stat().st_size==n*224*416*4 and [json.loads(line) for line in (p/'events.jsonl').read_text('utf8').splitlines()]==m['events']
    for r in rows:check_row(r)
    d=np.memmap(p/'depth.f32',mode='r',dtype='<f4',shape=(n,224,416))
    e=decode(p,m,rows,ims,t,marks);link=Path(os.path.relpath(p/'video/play.html',O)).as_posix()
    x,y,u,v=m['roi'];seed=np.load(p/'selection.npz');prez=float(np.nanmedian(seed['z_m'][y:v,x:u]))*100;startz=float(np.nanmedian(d[0,y:v,x:u]))*100
    a=dict(label=tag,trial=p.name,time=m['created'],frames=n,reason=m['reason'],duration_s=num(t[-1]),skip_delta=int(rows[-1]['skipped_total'])-int(rows[0]['skipped_total']),max_gap_ms=num(np.diff(t).max()*1000),original_max_frame_MAE=e[0],review_max_frame_MAE=e[1],selection_cm=num(prez),first_cm=num(startz),age_s=num((float(seed['ts_ns'])-float(seed['selected_ts_ns']))/1e9),link=link)
    attempts.append(a);print(tag,a,flush=True)
    if confirm is None:
        assert m['reason']=='BASELINE_LOST' and not marks and rows[0]['C_reason']=='depth_conflict';continue
    rec=replay(p,False);records.append(rec)
    for k in TAGS:
        assert all(rec['audit'][k][key]==val for key,val in m['audit'][k].items())
    # Independent retrospective scene-change proxy. Never sent to a tracker.
    roi=ims[:,49:81,219:251,1];region=ims[:,44:86,214:256,1]
    def sim(stack):
        tmp=np.median(stack,axis=0).astype('u1')
        return np.array([cv.minMaxLoc(cv.matchTemplate(q,tmp,cv.TM_CCOEFF_NORMED))[1] for q in region])
    before,after=sim(roi[:25]),sim(roi[-25:]);depth=d[:,53:75,223:247];valid=(depth>.22)&(depth<.55);cov=valid.mean((1,2))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);z=np.nanmedian(np.where(valid,depth,np.nan),axis=(1,2))
    cue=m['events'][1]['frame'];release=m['events'][2]['frame'];out=first((before<.8)&(cov<.35),cue)
    present=(cov>=.35)&(abs(z-np.nanmedian(z[-30:]))<.05)
    lo,back,hi=[first((after>=th)&present,release) for th in [.85,.90,.95]]
    audit=m['audit']['V15.9'];long=m['audit']['V15.9L'];restored=audit['restored_frames'];lock=restored[0] if restored else None
    for k in TAGS:
        v1=m['audit'][k];stats.append(dict(label=tag,trial=p.name,version=k,**v1))
    for i,r in enumerate(rows):
        traces.append(dict(label=tag,frame=i+1,elapsed_s=num(t[i]),before_corr=num(before[i]),after_corr=num(after[i]),valid_fraction=num(cov[i]),z_cm=num(z[i]*100),state=r['V15.9_state'],route=r['V15.9_route'],reason=r['V15.9_reason'],hits=r['V15.9_hits'],long_state=r['V15.9L_state']))
    last_active=max(i for i,r in enumerate(rows) if r['V15.9L_state'] in ('SEARCH','VERIFY','CONFIRM'))
    item=dict(label=tag,trial=p.name,cue_gap_s=num(m['events'][2]['t_s']-m['events'][1]['t_s']),first_low_support=out+1,back85=lo+1,back90=back+1,back95=hi+1,proxy_gap_s=num(t[back]-t[out]),confirm=confirm,confirm_lag_s=num(t[confirm-1]-t[back]),z_before_cm=num(np.nanmedian(z[:30])*100),z_after_cm=num(np.nanmedian(z[confirm:])*100),first_lock=lock,delay_s=num(t[lock-1]-t[back]) if lock else None,locks_since_first=sum(r['V15.9_state']=='LOCK' for r in rows[lock-1:]) if lock else None,span_since_first=n-lock+1 if lock else None,last_search=last_active+1,search_from_proxy_s=num(t[last_active]-t[back]) if not lock else None,search_after_confirm_s=long.get('active_s'))
    evidence.append(item);print(item,flush=True)
    samples=[(25,'准备'),((out+back)//2+1,'区域遮挡'),(back+1,'接近片尾外观'),(lock or confirm,'恢复锁定' if lock else '人工确认')]
    pictures=''.join(tile(ims[i-1],i,c) for i,c in samples)
    msg=f"提示间隔 {item['cue_gap_s']:.2f} 秒。固定区域深度中位数 {item['z_before_cm']:.1f} → {item['z_after_cm']:.1f} cm。人工确认在第 {confirm} 帧。"
    if lock:msg+=f"首次恢复后锁定 {item['locks_since_first']}/{item['span_since_first']} 帧，再失锁 {audit['re_losses']} 次。"
    else:msg+=f"长窗口在第 {last_active+1} 帧结束搜索。按画面估算覆盖 {item['search_from_proxy_s']:.2f} 秒，按确认后统计 {long['active_s']:.2f} 秒。"
    panels.append(f'<section><h3>{tag}　<a href="{link}">播放原画与对照 →</a></h3><div>{pictures}</div><p>{msg}</p></section>')
    if tag=='D04-2':
        assert all(rows[i-1]['V15.9_state']!='LOCK' for i in range(323,333));q=after[322:332];zq=z[322:332]*100
        extra=''.join(tile(ims[i-1],i,rows[i-1]['V15.9_state']) for i in (322,323,330,333))
        panels.append(f'<section><h3>D04-2 局部复核 · 失锁不等于物体消失</h3><div>{extra}</div><p>第 323–332 帧连续 10 帧未锁定，第 333 帧恢复，间隔 {t[332]-t[322]:.3f} 秒。期间局部图像与片尾模板相关性 {q.min():.3f}–{q.max():.3f}，固定区深度 {zq.min():.1f}–{zq.max():.1f} cm。第 323 帧日志为外观未匹配，随后局部与整体两条匹配路径多次交替，应复核连续确认计数。</p></section>')
for name,data in [('archives',attempts),('algorithms',stats),('scene',evidence),('frame_proxies',traces)]:csvout(name+'.csv',data)
(O/'replayed.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),'utf8')
page="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V15.9 实物录像复核</title>
<style>body{max-width:1160px;margin:32px auto;color:#15324a;background:#f7fafb;font:16px/1.75 'Microsoft YaHei',sans-serif;padding:0 18px}header,section{padding:16px 22px;margin:16px 0;background:white;border:1px solid #dbe7ec;border-radius:9px}h1,h2,h3{line-height:1.3}a{color:#086b74}h3 a{font-size:15px}div{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}figure{margin:0}img{width:100%}figcaption{font-size:14px}table{width:100%;border-collapse:collapse;background:white}th,td{padding:9px;text-align:left;border-bottom:1px solid #dbe7ec}th{background:#143954;color:white}small{color:#386376}b{color:#046b68}@media(max-width:760px){div{grid-template-columns:1fr 1fr}table{font-size:13px}}</style>
<small>2026-12-25　/　Aurora S　/　V15.9-D.1　/　实物同帧对照</small><h1>纸盒后移与替换：录像、深度和状态复核</h1>
<header><b>结论：后移恢复 3/3，首次恢复后不中断 2/3。替换实验中，D08 长窗口有有效观察，D09 需复测。</b><p>共 8 段原始记录，含 5 次正式实验 1,929 帧、3 次准备中断 128 帧。两类 MP4 共 16 个，逐帧解码，与原始图像或按日志重绘的叠加图计算像素差。5 次正式实验重放 4 路算法，关键决策字段一致。此处为程序复核，并非人工逐帧身份真值。</p></header>
<h2>01　同一输入下的恢复与拒绝</h2><table><tr><th>试次</th><th>首次恢复帧</th><th>确认后锁定</th><th>确认后距离候选</th><th>长窗口确认后搜索</th></tr>"""
for label,r in zip(evidence,records):
    a=r['audit']['V15.9'];l=r['audit']['V15.9L'];active='—' if 'active_s' not in l else ('%.3f 秒'%l['active_s']);page+=f"<tr><td>{label['label']}</td><td>{label['first_lock'] or '无'}</td><td>{a['post_lock']}/{a['post_frames']}</td><td>{a['post_candidate']}</td><td>{active}</td></tr>"
page+='</table><p>首次恢复、确认后锁定和距离候选三列为标准 V15.9。D04 三次恢复均走局部核心路径，V15.9L 同步恢复；V15.6-C 与 V15.8 都未恢复。D08、D09 标准三路第 140 帧已停止搜索，不能据此证明拒绝了替代物。长窗口到第 266 帧仍在搜索，未见再锁定或距离候选。D09 未满 3 秒有效确认后搜索，不计通过。</p><h2>02\u3000原始画面抽帧与时间定位</h2>'+''.join(panels)
page+='<h2>03\u3000准备阶段的三次中断</h2><table><tr><th>录像</th><th>选框距开录</th><th>选框区深度</th><th>开录首帧同区深度</th></tr>'
for a in attempts[:3]:page+=f"<tr><td><a href='{a['link']}'>{a['label']}</a></td><td>{a['age_s']:.1f} 秒</td><td>{a['selection_cm']:.1f} cm</td><td>{a['first_cm']:.1f} cm</td></tr>"
page+="""</table><p>三个旧选框的深度与首帧不符，C 版第一帧即报深度冲突。未出现遮挡提示，不计入正式后移分母。建议把原盒放稳在 30 cm 后再重新选框，不沿用 40 cm 选区。</p>
<h2>04　证据边界与复算</h2><p>D09 人工确认落后于画面参考约 8 秒，固定区域深度也相差约 3.1 cm，建议使用定位挡块再测。D04-2 的首次可见参考对相关阈值较敏感（0.90 对应第 111 帧，0.95 对应第 230 帧），不宜据此推断精准恢复耗时。</p><p>时间以相机时间戳为准；3 秒是界面指令，不是实测完全遮挡时长。操作标签来自人工按钮。取原图绿色通道 (219,49) 起 32×32 区域，前后各 25 帧中值作离线模板，在 ±5 像素搜索。连续 3 帧片尾模板相关性 ≥0.90、深度有效占比 ≥35%、深度距片尾中位值不超过约 5 cm，取首帧作重新可见参考。阈值 0.85、0.95 的敏感性见 scene.csv，不能代表精确身份或真实运动起点。</p><p>固定深度区为 x=223–246、y=53–74，仅取 22–55 cm，按帧求中位数，再取开头 30 帧和确认后各帧的中位数。不以此代替尺量或声称测距精度。每段图像均来自实物原始帧；框、按键和锁定不是身份真值。</p>
<a href=archives.csv>记录完整性</a>　<a href=algorithms.csv>四路状态统计</a>　<a href=scene.csv>场景时间</a>　<a href=frame_proxies.csv>逐帧代理量</a>　<a href=replayed.json>重放记录</a></html>"""
(O/'report.html').write_text(page,'utf8');print('PASS',sum(i['frames'] for i in attempts),len(traces))
