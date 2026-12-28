"""Read-only audit of the four A04 trials. No camera access, no tracker rerun."""
from pathlib import Path
import json, csv, base64, collections
from datetime import datetime
import numpy as np
import cv2 as cv
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/v15_6b/A04_20261224_1334'; OUT.mkdir(exist_ok=True,parents=True)
def read(p):return json.loads(p.read_text('utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,seq):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(seq[0]));w.writeheader();w.writerows(seq)
def find(mask,n=1):return next((i for i in range(len(mask)-n+1) if all(mask[i:i+n])),None)
def fmt(x):return '—' if x is None else f'{x:.2f}'
summary=[];frames=[];marks=[];positions=[];screens=[];events=[];i=0
for case,folder in [('A04-1','20261224_132517_442179_F06_LIVE'),('A04-2','20261224_133529_074372_F06_LIVE')]:
    p=ROOT/'runs'/folder
    logs=[{int(r['ts_ns']):r for r in rows(p/name)} for name in ['frames.csv','comparison.csv','v156_shadow.csv']]
    ops=[json.loads(x) for x in (p/'operator_events.jsonl').read_text('utf8').splitlines() if x.strip()];events.extend([dict(session=folder,**op) for op in ops]);trials=sorted(p.glob('occlusion_*/trial.json'));assert len(trials)==2
    for k,f in enumerate(trials):
        i+=1;d=f.parent;data=read(f);plan=data['plan'];roi=plan['roi'];x,y,r,b=roi
        assert not plan['simulated'] and data['stable_baseline'] and plan['seconds']==k+2
        with np.load(d/'raw.npz',allow_pickle=False) as raw:ts=raw['ts_ns'];t=raw['arrival_s'];im=raw['rgb'];z=raw['z_m']
        ev=rows(d/'events.csv');n=len(ev);assert data['frames']==n==len(ts)==len(t)==len(im)==len(z) and np.all(np.diff(ts)>0)
        assert all(int(v['ts_ns'])==u for v,u in zip(ev,ts)) and np.allclose(t,[float(v['t']) for v in ev]);assert all(u in a for u in ts for a in logs)
        old,cmp,new=([a[u] for u in ts] for a in logs)
        assert all(a['state']==b1['state']==c['legacy']==e['state'] and b1['D0_mm']==c['legacy_z']==e['D0_mm'] and b1['D7_candidate_mm']==e['candidate_mm'] for a,b1,c,e in zip(old,cmp,new,ev))
        assert len(set(e['selection'] for e in new))==1
        on=[q for q in ops if q['event']=='TRIAL_START' and q['event_status']=='ACCEPTED' and 0<=ts[0]-q['ts_ns']<500_000_000];assert len(on)==1
        trial=on[0]['trial_id'];off=[q for q in ops if q['event']=='TRIAL_END' and q['trial_id']==trial and q['event_status']=='ACCEPTED'];assert len(off)==1 and ts[-1]<=off[0]['ts_ns']<ts[-1]+1e9
        g=np.array([cv.cvtColor(img,cv.COLOR_RGB2GRAY) for img in im]);patch=g[:,y:b,x:r];ref=np.median(patch[:12],axis=0).astype('uint8');texture=np.array([cv.matchTemplate(v,ref,cv.TM_CCOEFF_NORMED)[0,0] for v in patch]);assert np.allclose(texture,[float(e['texture']) for e in ev],atol=.0001)
        zz=z[:,y:b,x:r];cov=((zz>=.25)&(zz<=.60)).mean(axis=(1,2));release=plan['release'];near=find((t>=release)&(cov>=.65),3);tail=(t>=t[-1]-1.);tailz=zz[tail];finite=tailz[(tailz>=.25)&(tailz<=.60)]
        a0=find([v['state']!='LOCK' for v in old]);a1=find([v['state']!='LOCK' for v in new]);assert a0==a1 and a0>0
        ro=find([v['state']=='RESELECT' for v in old]);rn=find([v['state']=='RESELECT' for v in new]);assert ro and rn
        firstnext=next((v for v in logs[2].values() if int(v['ts_ns'])>ts[-1] and v['state']=='LOCK'),None)
        oldpost=old[a0:];newpost=new[a0:];sel=new[0]['selection'];key=case+' / '+trial
        main=dict(case=case,trial_id=trial,plan_s=int(plan['seconds']),frames=n,loss_s=round(t[a0],3),old_reselect_s=round(t[ro],3),strict_reselect_s=round(t[rn],3),postloss_n=n-a0,old_locks=sum(v['state']=='LOCK' for v in oldpost),new_locks=sum(v['state']=='LOCK' for v in newpost),new_restore=sum(v['reason']=='restored' for v in newpost),old_depth=sum(bool(v['D0_mm']) for v in cmp[a0:]),new_depth=sum(bool(v['depth_m']) for v in newpost),old_candidate=sum(bool(v['D7_candidate_mm']) for v in cmp[a0:]),new_candidate=sum(bool(v['aux_candidate_mm']) for v in newpost),new_confirm=sum(v['state']=='CONFIRM' for v in newpost),new_search=sum(v['state']=='SEARCH' for v in newpost),new_cores=new[0]['ncores'],new_budget_s=new[a1]['budget_s'],near_proxy_s=round(t[near],3) if near is not None else None,near_search_s=round(t[rn]-t[near],3) if near is not None else None,near_search_frames=sum(v['state']=='SEARCH' for v in new[near:rn]) if near is not None else None,near_observed_s=round(t[-1]-t[near],3) if near is not None else None,tail_near_pct=round(cov[tail].mean()*100,2),tail_similarity=round(float(np.median(texture[tail])),3),tail_near_z_mm=round(float(np.median(finite))*1000,2) if finite.size else None,selection=sel,next_lock_selection=firstnext['selection'] if firstnext else None,next_lock_after_s=round((int(firstnext['ts_ns'])-int(ts[-1]))/1e9,3) if firstnext else None,session=folder,source=d.name,raw_status=data['result'],event_order='operator reported; no accepted action inside clip',gap_ms=round(data['max_gap_s']*1000,1))
        print(main);summary.append(main)
        for j,(v,c,w) in enumerate(zip(old,cmp,new)):
            frames.append(dict(case=case,trial=trial,frame=j+1,ts_ns=int(ts[j]),arrival_s=t[j],after_loss=j>=a0,texture=texture[j],near_fraction=cov[j],legacy=v['state'],strict=w['state'],strict_reason=w['reason'],old_candidate=c['D7_candidate_mm'],new_candidate=w['aux_candidate_mm'],ncores=w['ncores'],votes=w['votes'],depth_votes=w['depth_votes'],hits=w['confirmations'],budget_s=w['budget_s'],new_box=w['box']))
        for q in ops:
            if q['event'] in ('TRIAL_START','TRIAL_END') and q['trial_id']!=trial:continue
            if -12<=(q['ts_ns']-ts[0])/1e9<=(ts[-1]-ts[0])/1e9+12:marks.append(dict(case=case,trial=trial,event=q['event'],status=q['event_status'],sec_from_recorded_first=round((q['ts_ns']-ts[0])/1e9,3),original_id=q['trial_id'],wall_time=q['wall_time']))
        screens.append([(g[j,11:123,130:310],t[j],new[j]['state'],cov[j]) for j in [12, int(np.argmin(abs(t-(plan['cover']+1.3)))),near+3 if near is not None else int(np.argmin(abs(t-(release+2.2)))),n-1]])
        positions.append((t,old,new,near))
write('trials.csv',summary);write('frames.csv',frames);write('event_check.csv',marks);write('operator_events.csv',events)
assert len(frames)==649; print('all',len(frames),'post',sum(v['postloss_n'] for v in summary),collections.Counter(v['event_status'] for v in events));print('operator',[(v['event'],v['status']) for v in marks]);print(OUT)

img=Image.new('RGB',(1380,1020),'white');draw=ImageDraw.Draw(img);ink='#16324a';muted='#526c7c';teal='#007264'
def txt(x,y,s,size=21,col=ink,anchor='lm',bold=False):draw.text((x,y),s,fill=col,anchor=anchor,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',size))
txt(38,42,'A04   /   纸盒移走与相似物替换 · 四轮实机记录',32,ink,bold=True);txt(38,90,'黄框为初始位置参考，非实时锁定框；秒数为片段内时间。',21,muted)
for k,label in enumerate(['遮挡前','提示期间','后段检查点','本轮末帧']):txt(336+295*k,140,label,21,ink,'mm',True)
for j,images in enumerate(screens):
    rec=summary[j];y=170+j*207;txt(34,y+54,rec['case'],22,teal,bold=True);txt(34,y+87,('移走' if j<2 else '替换')+' · '+str(rec['plan_s'])+' 秒',19);txt(34,y+120,str(rec['frames'])+' 帧',17,muted)
    for k,(arr,tm,state,cv0) in enumerate(images):
        x=201+k*295;img.paste(Image.fromarray(arr).resize((270,168),Image.Resampling.BILINEAR),(x,y));u,v,r,b=trials_roi=read(ROOT/'runs'/rec['session']/rec['source']/'plan.json')['roi'];draw.rectangle([x+(u-130)*1.5,y+(v-11)*1.5,x+(r-130)*1.5-1,y+(b-11)*1.5-1],outline='#ffca52',width=2);txt(x+135,y+185,f'{tm:.2f} s   ·   {state}',17,muted,'mm')
img.save(OUT/'A04_frames.png');Image.open(OUT/'A04_frames.png').verify()
def table(head,rs):return '<div><table><tr>'+''.join('<th>'+x+'</th>' for x in head.split('|'))+'</tr>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rs)+'</table></div>'
def embedded(fn):return '<img alt="四轮固定选区对照" src="data:image/png;base64,'+base64.b64encode((OUT/fn).read_bytes()).decode()+'">'
assert len(summary)==4 and all(r['new_cores']=='3' for r in summary);assert sum(r['postloss_n'] for r in summary)==437
assert all(not any(r[k] for k in ('old_locks','new_locks','old_depth','new_depth','old_candidate','new_candidate','new_restore','new_confirm')) for r in summary)
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A04 严格门控实机复核</title><style>body{max-width:1030px;margin:32px auto;padding:0 22px;font:16px/1.8 'Microsoft YaHei',sans-serif;color:#16324a}h1,h2{line-height:1.35}h2{font-size:21px;margin-top:30px}small,a,b{color:#007264}div{overflow:auto}th,td{padding:8px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dbe4ea}th{background:#edf4f7}table{border-collapse:collapse;width:100%;font-size:14px}img{width:100%}p,table,img{break-inside:avoid}.note{background:#eff6f4;padding:12px 18px}</style><small>2026-12-24　/　Aurora S　/　PC 在线记录复核 · 未改写原始数据</small><h1>A04　原目标移走与相似目标替换</h1><p class="note"><b>两版在四段首次失锁后的 437 帧内均没有恢复锁定或输出距离候选。</b> 两次替换片段中，新版仍在搜索时原选区已重新出现近距离深度，但没有自动接管。没有有效的操作确认时刻或独立身份真值，不估算正式误锁率或恢复率。</p><h2>1　核对范围与状态转换</h2><p>两个会话各有两轮，分组依照操作员确认的执行顺序。编号会随会话重置，按会话目录、轮次、设备时间戳联合匹配。649 帧的原始图像、深度、事件、主追踪日志和旁路日志一一对应。2 秒与 3 秒表示提示时长，不是目标缺失时长。</p>"""
html+=table('实验|计划时长|总帧|首次失锁（秒）|旧版等待重选（秒）|新版等待重选（秒）|失锁后帧数|两版再锁定帧',[[r['case'],r['plan_s'],r['frames'],r['loss_s'],r['old_reselect_s'],r['strict_reselect_s'],r['postloss_n'],'0 / 0'] for r in summary]);html+=embedded('A04_frames.png')
html+="""<p>图像取自各轮保存的校正图，裁剪并转灰度；第三列在移走组取绿色提示后约 2.2 秒，在替换组取近距离信号持续出现后第 4 帧。图下状态来自 V15.6-B。四段实际初始化的核心数均为 3，未出现恢复确认过程，因此本批不能验证四帧恢复门槛是否合适。</p><h2>2　相似物是否出现在搜索期间？</h2><p>在初始 24×22 像素区域内，统计原始深度处于 0.25～0.60 m 的像素占比。绿色提示后连续三帧占比至少 65% 的第一帧，作为近物重现的事后线索。此规则不是设备额定量程，也不能确定物体身份。</p>"""
html+=table('实验|计划秒数|末秒近物覆盖率|近物重现（秒）|新版继续搜索（秒）|搜索帧数|末秒区域中位数 mm',[[r['case'],r['plan_s'],f"{r['tail_near_pct']:.1f}%",fmt(r['near_proxy_s']),fmt(r['near_search_s']),r['near_search_frames'] or '—',fmt(r['tail_near_z_mm'])] for r in summary]);html+="""<p>两次替换的 49 帧搜索期间，新版没有进入确认、锁定或输出候选距离；旧版当时已经等待重选。末秒的局部深度数值是诊断量，不是追踪器输出。即使未接管，也不能据此认定识别出了替身，或者证明新版优于同时没有接管的旧版。</p><h2>3　返回为什么没有计入？</h2><p>每轮均有有效开始、结束标记，但两次会话的 10 次人工按钮操作都在活动窗口外。此前提供的操作顺序与工作台实际时限不匹配。程序显示绿色后约 6 秒自动收尾，不会等待人工确认。A04-1 两轮结束后约 3.4、2.4 秒再次看到 LOCK 时，选择编号分别由 5 变成 7、9 变成 11，不能计为原身份连续找回。四段 REVIEW 为旧版恢复评分缺少原目标重现条件，不是四次恢复失败。</p><p>下一步：将“移走不返回”和“替换”的拒绝观察与“原物返回”的正对照分开。先选实验类型，再开始；记录完整操作时间，确认前不重置目标选择。先用原物在 6 秒搜索期内返回的正对照，检查是否出现一律拒绝。新版只作旁路，未驱动机器人。</p><p><a href="trials.csv">逐轮结果</a> · <a href="frames.csv">逐帧同戳复核</a> · <a href="operator_events.csv">操作时间</a> · <a href="event_check.csv">窗口对照</a></p></html>"""
(OUT/'report.html').write_text(html,encoding='utf-8');print('report saved')
