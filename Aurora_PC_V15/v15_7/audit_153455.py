"""Read-only audit of December 24 afternoon trials. No device connections."""
import sys,csv,json,ast,itertools,hashlib
from pathlib import Path
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_7.recovery import tracker
from v15_5_console import filter_depth
from v15_5d.stabilizer import Stabilizer
S=ROOT/'runs/20261224_153455_441065_V156C_LIVE'
OUT=ROOT/'results/v15_7/audit_20261224_153455';OUT.mkdir(parents=True,exist_ok=True)
CASES={'C01':'A_VISIBLE','C02':'A_MOVED_VISIBLE','C04':'EMPTY_VISIBLE','C05':'B_VISIBLE'}
def read(p):return json.loads(p.read_text('utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,a):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def trials():return sorted((read(f) for f in S.glob('C*/trial.json')),key=lambda m:m['created'])
def raw(p,n):
    lay=read(p/'layout.json');assert lay['bgr_shape']==[224,416,3] and lay['depth_shape']==[224,416]
    return (np.memmap(p/'frames.bgr',mode='r',dtype='u1').reshape(n,224,416,3),np.memmap(p/'depth.f32',mode='r',dtype='<f4').reshape(n,224,416))
def run():
    all_trials=trials();valid=[m for m in all_trials if m['state']=='COMPLETE'];assert [m['case'] for m in valid]==list(CASES)*2
    write('inventory.csv',[{k:m[k] for k in ['trial_id','case','created','state','reason','frames','planned_s','selection']} for m in all_trials]);checks=[];events=[];frames=[];summary=[];trans=[]
    for j,m in enumerate(valid):
        p=S/m['trial_id'];key=f"{1+j//4}-{m['case']}";r=rows(p/'frames.csv');n=len(r);ts=np.fromfile(p/'ts.i64',dtype='<i8');im,d=raw(p,n)
        assert not m['simulated'] and m['planned_s']==3 and n==m['persisted']==m['frames']==len(ts) and min(np.diff(ts))>0
        assert all(a['trial_id']==p.name and int(a['selection'])==m['selection'] and int(a['frame'])==i+1 and int(a['ts_ns'])==ts[i] for i,a in enumerate(r))
        ev=[json.loads(s) for s in (p/'events.jsonl').read_text('utf-8-sig').splitlines()];assert ev==m['events'] and all(e['accepted'] and e['trial_id']==p.name and e['ts_ns']==ts[e['frame']-1] for e in ev)
        assert [e['event'] for e in ev]==['TRIAL_START','COVER_CUE','UNCOVER_CUE','PENDING',CASES[m['case']],'TRIAL_END']
        events.extend(dict(key=key,**e) for e in ev);conf=m['confirmation_frame'];post=(ts[-1]-ts[conf-1])/1e9;assert conf==ev[4]['frame'] and post>=6
        assert 'V15.7_state' not in r[0] and {'B_state','C_state'}<=r[0].keys()
        with np.load(p/'selection.npz') as a:g0=cv.cvtColor(a['bgr'],cv.COLOR_BGR2GRAY);z0=a['z_m'];sel=int(a['ts_ns'])
        assert sel<ts[0];x,y,b,h=m['roi'];gs=np.array([cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in im]);ref=g0[y:h,x:b];tail=np.median(gs[-14:,y:h,x:b],axis=0).astype('uint8')
        models={k:tracker(k) for k in ('B','C','V15.7')};filt={k:Stabilizer('D7') for k in models}
        for model in models.values():model.select(int(ts[0])-66666667,g0,z0,m['roi'])
        records=[];diff={k:0 for k in ('B','C')};bd=diff.copy();rd=diff.copy()
        for i,(t,g,dep,live) in enumerate(zip(ts,gs,d,r)):
            z=filter_depth(dep);patch=g[y:h,x:b];cc=lambda a,ref:float(cv.matchTemplate(a,ref,cv.TM_CCOEFF_NORMED)[0,0]);sim=cc(patch,ref);assert abs(sim-float(live['similarity']))<1e-4
            heat=cv.matchTemplate(g,ref,cv.TM_CCOEFF_NORMED);_,peak,_,(u,v)=cv.minMaxLoc(heat);crop=z[v:v+h-y,u:u+b-x];good=crop[(crop>=.25)&(crop<=.6)];fixed=z[y:h,x:b]
            item=dict(key=key,trial=p.name,frame=i+1,ts_ns=int(t),arrival_s=round(float(live['arrival_s']),4),phase=live['phase'],sim=round(sim,4),tail_sim=round(cc(patch,tail),4),fixed_near=round(float(((fixed>=.25)&(fixed<=.60)).mean()),3),peak=round(peak,4),dx=u-x,dy=v-y,match_near=round(len(good)/crop.size,3),match_mm=round(float(np.median(good))*1000,1) if len(good) else None)
            for k,model in models.items():
                e=model.update(int(t),g,z);f=filt[k].update(int(t)/1e9,e.depth_m*1000 if e.depth_m is not None else None,e.box,e.state=='LOCK',9,m['selection'])
                if k in diff:
                    diff[k]+=e.state!=live[k+'_state'];bd[k]+=str(e.box or '')!=live[k+'_box'];rd[k]+=e.reason!=live[k+'_reason']
                    for col in ('state','reason','box','z_m','candidate_mm','votes','depth_votes','hits','d7'):item[k+'_live_'+col]=live[k+'_'+col]
                vals=dict(state=e.state,reason=e.reason,box=e.box,z_m=e.depth_m,candidate_mm=f.mm if f.state=='OUTPUT' else None,votes=e.votes,depth_votes=e.depth_votes,hits=e.confirmations,d7=f.state,budget_s=e.budget_s,score=round(e.score,5))
                item.update({k+'_replay_'+c:val for c,val in vals.items()})
            records.append(item)
        frames.extend(records);checks.append(dict(key=key,trial=p.name,frames=n,events=len(ev),cue_s=round(ev[2]['t_s']-ev[1]['t_s'],3),confirm=conf,post_n=n-conf,post_s=round(post,4),Hz=round((n-1)*1e9/(ts[-1]-ts[0]),3),max_gap_ms=round(max(np.diff(ts))/1e6,3),live_columns=len(r[0]),live_V157=False,roi=m['roi'],B_state_diff=diff['B'],C_state_diff=diff['C'],B_box_diff=bd['B'],C_box_diff=bd['C'],B_reason_diff=rd['B'],C_reason_diff=rd['C']))
        for method in ['B_live','C_live','B_replay','C_replay','V15.7_replay']:
            col=lambda name:[a[method+'_'+name] for a in records];st=col('state');reason=col('reason');lock=np.array([s=='LOCK' for s in st]);can=np.array(list(map(bool,col('candidate_mm'))));depth=np.array(list(map(bool,col('z_m'))));loss=next(i for i in range(ev[1]['frame'],n) if not lock[i]);res=[i for i in range(loss,n) if reason[i].startswith('restored')];to=next((i for i in range(loss,n) if st[i]=='RESELECT'),None)
            time=lambda i:records[i]['arrival_s'] if i is not None else None
            for state,idx in itertools.groupby(range(n),key=st.__getitem__):
                a=list(idx);i=a[0];trans.append(dict(key=key,method=method,start=i+1,end=a[-1]+1,t_s=time(i),state=state,reason=reason[i],box=col('box')[i],z=col('z_m')[i],hits=col('hits')[i],votes=col('votes')[i],dv=col('depth_votes')[i]))
            summary.append(dict(key=key,method=method,n=n,loss=loss+1,loss_s=time(loss),timeout=to+1 if to is not None else None,timeout_s=time(to),restore_frames=';'.join(str(i+1) for i in res),restore_s=';'.join(str(time(i)) for i in res),after_n=n-loss,after_locks=int(sum(lock[loss:])),after_2d=int(sum((lock&~depth)[loss:])),after_candidates=int(sum(can[loss:])),post_n=n-conf,post_lock=int(sum(lock[conf:])),post_candidates=int(sum(can[conf:])),no_depth_candidates=int(sum(can&(~lock|~depth))),final=st[-1]))
        print(checks[-1],flush=True)
    for name,data in [('summary',summary),('frames',frames),('checks',checks),('events',events),('transitions',trans)]:write(name+'.csv',data)
    write('versions.csv',[dict(file=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [ROOT/f for f in ['v15_6b/recovery.py','v15_6c/recovery.py','v15_7/recovery.py','v15_5d/stabilizer.py','v15_5_console.py']]])
    print('frames',len(frames),'events',len(events))
if __name__=='__main__':run()
