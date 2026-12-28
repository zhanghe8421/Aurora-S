"""Compare accepted online results; do not re-run the algorithms or fill missing values."""
from pathlib import Path
import sys,ast,csv,json,base64,itertools,statistics as st
import numpy as np, cv2 as cv
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
P=ROOT/'runs'/sys.argv[1];assert P.name.endswith('F06_LIVE')
D=ROOT/'results/v15_6'/('A03_'+P.name[:15]);D.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text('utf8'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(fn,data):
    with (D/fn).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def iou(box,orig):
    if not box:return 0.
    x,y,r,b=box;u,v,j,k=orig;inter=max(0,min(j,r)-max(x,u))*max(0,min(k,b)-max(y,v));return inter/((r-x)*(b-y)+(j-u)*(k-v)-inter)
def first(mask,k=3):return next((i for i in range(len(mask)-k+1) if all(mask[i:i+k])),None)
def table(head,lines):return '<div><table><tr>'+''.join('<th>'+k+'</th>' for k in head.split('|'))+'</tr>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in line)+'</tr>' for line in lines)+'</table></div>'
logs={name:{int(x['ts_ns']):x for x in rows(P/name)} for name in ['frames.csv','v156_shadow.csv','comparison.csv']}
summary=[];allframes=[];trials=[];pics={};trace={};lat=[]
for i,f in enumerate(sorted(P.glob('occlusion_*/trial.json')),1):
    q=f.parent;info=read(f);plan=info['plan'];assert not plan['simulated'];box=plan['roi'];r=rows(q/'events.csv');
    with np.load(q/'raw.npz',allow_pickle=False) as a:
        ts=a['ts_ns'];t=a['arrival_s'];im=a['rgb'];z=a['z_m']
    n=len(ts);assert len(t)==len(r)==len(z)==len(im)==n==info['frames'] and all(np.diff(ts)>0)
    assert all(int(e['ts_ns'])==s for e,s in zip(r,ts)) and all(s in m for s in ts for m in logs.values())
    assert np.allclose(t,[float(v['t']) for v in r]);s=[logs['v156_shadow.csv'][k] for k in ts];c=[logs['comparison.csv'][k] for k in ts]
    assert all(a['legacy']==b['state']==d['state'] and a['legacy_z']==d['D0_mm']==b['D0_mm'] for a,b,d in zip(s,r,c))
    assert all(not a['aux_candidate_mm'] or (a['state']=='LOCK' and a['aux_d7_state']=='OUTPUT') for a in s)
    X,Y,R,B=box;gray=np.array([cv.cvtColor(img,cv.COLOR_RGB2GRAY) if img.ndim==3 else img for img in im]);g=gray[:,Y:B,X:R];ref=np.median(g[:12],axis=0).astype('uint8');tex=np.array([cv.matchTemplate(v,ref,cv.TM_CCOEFF_NORMED)[0,0] for v in g]);assert np.allclose(tex,[float(e['texture']) for e in r],atol=.0001)
    latency=[float(v['shadow_ms']) for v in s];lat+=latency
    m1=np.array([iou(json.loads(v['box']),box) for v in r]);m2=np.array([iou(ast.literal_eval(v['box']) if v['box'] else None,box) for v in s]);
    lock1=np.array([v['state']=='LOCK' for v in r]);lock2=np.array([v['state']=='LOCK' for v in s]);cand1=np.array([bool(v['candidate_mm']) for v in r]);cand2=np.array([bool(v['aux_candidate_mm']) for v in s]);
    eligible=bool('abort' not in plan and info['stable_baseline'] and info['max_gap_s']<=.35 and all(lock2[t<2.5]))
    event=[];cursor=0
    while True:
        begin=first((np.arange(n)>=cursor)&(t>=2.5)&(tex<.55),2)
        if begin is None:break
        end=first((np.arange(n)>begin)&(tex>=.90),3)
        event.append((begin,end))
        if end is None:break
        cursor=end+3
    trial=dict(trial=i,folder=q.name,planned_s=plan['seconds'],frames=n,stable=eligible,raw_trial_status=info['result'],episodes=len(event),aborted=plan.get('abort',''),max_gap_ms=round(info['max_gap_s']*1000,1),select=box,version_ids=list(set(v['selection'] for v in s)),p95_ms=float(np.percentile(latency,95)))
    trials.append(trial);print('TRIAL',trial);trace[i]=(t,tex,lock1,lock2,event,s,r)
    for j,(a,b) in enumerate(event):
        stop=event[j+1][0] if j+1<len(event) else n;low=(tex<.55)&(np.arange(n)>=a)&(np.arange(n)<(b if b else n));
        if b is None:continue
        v=dict(trial=i,event=j+1,plan_s=plan['seconds'],start_s=round(t[a],3),back_s=round(t[b],3),observed_s=round(t[b]-t[a],3),device_span_s=round((int(ts[b])-int(ts[a]))/1e9,3),post_s=round(t[stop-1]-t[b],3),main=bool(eligible and len(event)==1 and t[stop-1]-t[b]>=3 and t[a]<=plan['release']+1.2))
        for prefix,lock,overlap,cand in [('old',lock1,m1,cand1),('new',lock2,m2,cand2)]:
            good=lock&(overlap>=.6)&(tex>=.90);hit=first(good[b:stop]);dep=first((good&cand)[b:stop]);lost=not all(lock[a:b]);ok=hit is not None and lost
            v.update({prefix+'_outcome':('restored' if ok else 'kept' if hit is not None else 'not_restored'),prefix+'_confirm_ms':round(1000*(t[b+hit+2]-t[b])) if hit is not None else None,prefix+'_first_lock_ms':round(1000*(t[b+hit]-t[b])) if hit is not None else None,prefix+'_depth_ms':round(1000*(t[b+dep+2]-t[b])) if dep is not None else None,prefix+'_low_lock':int(sum(low&lock)),prefix+'_low_offbox':int(sum(low&lock&(overlap<.6))),prefix+'_low_candidate':int(sum(low&cand)),prefix+'_post_aligned':int(sum(good[b:stop])),prefix+'_post_total':stop-b,prefix+'_final':bool(good[stop-1])})
        print(v);summary.append(v)
        if v['main'] and v['observed_s']>=2.5:
            pics[i]=[(int(idx),float(t[idx]),gray[idx],json.loads(r[idx]['box']),ast.literal_eval(s[idx]['box']) if s[idx]['box'] else None,r[idx]['state'],s[idx]['state']) for idx in (max(0,a-5),(a+b)//2,b,min(b+5,n-1),n-1)]
    for k in range(n):allframes.append(dict(trial=i,frame=k+1,ts_ns=int(ts[k]),arrival_s=t[k],texture=tex[k],old=r[k]['state'],new=s[k]['state'],old_iou=m1[k],new_iou=m2[k],old_candidate=r[k]['candidate_mm'],new_candidate=s[k]['aux_candidate_mm'],votes=s[k]['votes'],depth_votes=s[k]['depth_votes'],new_reason=s[k]['reason'],new_budget_s=s[k]['budget_s'],old_box=r[k]['box'],new_box=s[k]['box']))
write('trials.csv',trials);write('episodes.csv',summary);write('frames.csv',allframes);print('RESULT',len(trials),len(allframes),np.percentile(lat,[50,95]),'closed',(P/'session.json').exists());print(D)
