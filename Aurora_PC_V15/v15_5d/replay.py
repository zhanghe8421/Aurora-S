"""V15.5-D replay. Never opens a camera. Run via run.ps1 in the parent folder."""
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
from time import perf_counter_ns
import csv,json,math,statistics as st
import numpy as np
from stabilizer import Stabilizer,METHODS

BASE=Path(__file__).resolve().parents[1]/'results'
OUT=BASE/'v15_5d'
OUT.mkdir(exist_ok=True)

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

@dataclass(frozen=True)
class Sample:
    t:float
    z:float|None
    box:object
    locked:bool
    support:int
    frame:int
    ts:int

def records():
    manifest=read(BASE/'v15_5/review_20261223_A01_B03/trials.csv')
    assert [r['label'] for r in manifest]==['A01','A02','A03','B01','B02','B03']
    paths={r['label']:BASE/'v15_5'/r['source'] for r in manifest}
    for key,sub in [('L30','085848_195033_A2_30cm'),('L40','101015_399599_A3_40cm'),('FAIL','104026_482179_B1_lateral'),('SIDE','104407_089116_B1_lateral'),('AXIS','104848_106409_B2_axial')]:
        paths[key]=BASE/'v15_5b'/('20261223_'+sub)
    logs={};sources=[]
    for key,p in paths.items():
        rows=read(p/'frames.csv');ses=json.loads((p/'session.json').read_text('utf-8-sig'))
        old='track' in rows[0]
        if old:
            assert rows[0]['state']=='INIT';rows=rows[1:]
        assert len(rows)+1==ses['aligned'] and (old or len(rows)==90)
        first=int(rows[0]['ts_ns']);seq=[]
        for r in rows:
            ts=int(r['ts_ns']);z=r['track' if old else 'z_m'];box=json.loads(r['box'] or 'null');lock=r['state']=='LOCK'
            if not old: assert r['valid']=='True'
            seq.append(Sample((ts-first)/1e9,float(z)*1000 if z else None,box,lock,int(r['support']),int(r['frame']),ts))
        assert all(x.t<y.t for x,y in zip(seq,seq[1:]))
        logs[key]=seq
        sources.append(dict(key=key,path=str(p.relative_to(BASE)),n=len(seq),locked=sum(s.locked for s in seq),depth=sum(s.z is not None for s in seq),window='raw SDK / tracker' if old else '0.25-3 m before ROI',field='track' if old else 'z_m'))
    write('sources.csv',sources);return logs

def apply(seq,method,times=None):
    f=Stabilizer(method);out=[]
    for s in seq:
        start=perf_counter_ns()
        z=f.update(s.t,s.z,s.box,s.locked,s.support)
        if times is not None:times.append((perf_counter_ns()-start)*.001)
        assert z.mm is None or (s.locked and s.z is not None and math.isfinite(z.mm))
        out.append(z)
    return out

def metrics(key,method,seq,res):
    vals=[r.mm for r in res];v=[z for z in vals if z is not None];delta=[abs(b-a) for a,b in zip(vals,vals[1:]) if a is not None and b is not None]
    raw=sum(s.locked and s.z is not None for s in seq)
    return dict(run=key,method=method,n=len(seq),available=raw,outputs=len(v),eligible=sum(r.state=='OUTPUT' for r in res),caution=sum(r.state=='CAUTION' for r in res),review=sum(r.state=='REVIEW' for r in res),invalid=sum(r.state=='INVALID' for r in res),init=sum(r.state=='INIT' for r in res),fast=sum(r.reason=='fast' for r in res),median=st.median(v),sd=st.pstdev(v),pairs=len(delta),max_step=max(delta),gt10=sum(x>10 for x in delta),raw_mad=st.mean(abs(s.z-r.mm) for s,r in zip(seq,res) if r.mm is not None))

def transitions(seq,values):
    # Compare confirmed crossings in recorded depth only. NOT a physical time reference.
    ev=[]
    for a,b,d in [(30,41,1),(46,58,-1),(69,75.2,1)]:
        for k in [330,350,370]:
            ok=0;hit=None
            for s,z in zip(seq,values):
                if a<=s.t<b:
                    ok=ok+1 if z is not None and (z-k)*d>=0 else 0
                    if ok==3:hit=s.t;break
            ev.append((a,d,k,hit))
    return ev

def synthetic():
    # Injected engineering checks, not measurements. No future samples used.
    for name in ['spike','step_scale','step_fixed','ramp_scale','ramp_fixed','slow_fixed','reverse','drop','double_spike']:
        seq=[];truth=[]
        for i in range(210):
            movement=(100 if 'step' in name and i>=30 else min(100,max(0,i-30)*2) if 'ramp' in name else 0)
            if name=='slow_fixed':movement=min(100,max(0,i-30)*.75)
            if name=='reverse':movement=max(0,100-2*abs(i-80))
            z=300+movement;truth.append(z);size=round(32*300/z) if name.endswith('scale') else 32
            corrupt=(i in [30,50,70] and name=='spike') or (i in [30,31] and name=='double_spike');missing=name=='drop' and 30<=i<45
            seq.append(Sample(i/14,None if missing else z+int(corrupt)*40,[0,0,size,size],not missing,9,i,0))
        for m in METHODS:
            res=apply(seq,m);vals=[r.mm for r in res];errs=[abs(z-t) for z,t in zip(vals,truth) if z is not None]
            hit=next((i for i,t in enumerate(truth) if t>=390),None);delay=None
            if hit is not None:
                cross=next((i for i,v in enumerate(vals) if v is not None and v>=390),None)
                delay=(cross-hit)*1000/14 if cross is not None else None
            # Wrong holds: no output or <=0.1 mm change while truth moves by >=0.5 mm/frame.
            freeze=sum(abs(truth[i]-truth[i-1])>=.5 and (vals[i] is None or vals[i-1] is None or abs(vals[i]-vals[i-1])<=.1) for i in range(1,len(vals)))
            yield dict(freeze=freeze,scenario=name,method=m,suspect=sum(r.state in ('CAUTION','REVIEW') for r in res),false_accept_spike=sum(res[i].state=='OUTPUT' for i in ([30,31] if name=='double_spike' else [30,50,70])) if 'spike' in name else None,n=len(seq),out=sum(z is not None for z in vals),missing_input=sum(s.z is None for s in seq),withheld=sum(s.z is not None and z is None for s,z in zip(seq,vals)),spike_reject=sum(vals[i] is None for i in (30,50,70)) if name=='spike' else None,max_error_when_output=max(errs),mae_when_output=st.mean(errs),response90_ms=delay)

def tests():
    box=(10,20,50,60)
    for method in METHODS:
        f=Stabilizer(method);assert f.update(0,300,box).mm==300
        assert f.update(.07,305,box,False).mm is None
        assert f.update(.14,400,box).mm==400
        assert f.update(.21,None,box).mm is None
        assert f.update(.28,float('nan'),box).mm is None
        assert f.update(.35,300,box).mm==300
        assert f.update(.42,410,box,target=2).mm==410
        assert f.update(1.5,350,box,target=2).mm==350
        try:f.update(1.5,350,box)
        except ValueError:pass
        else:raise AssertionError('timestamp')
    f=Stabilizer(); f.update(0,300,box);assert f.update(.07,330,box).state=='REVIEW'
    assert f.update(.14,300,box).mm==300 and f.update(.21,300,box,support=4).mm is None
    assert f.update(.28,300,[1,1,1,2]).mm is None
    g=Stabilizer('D7');g.update(0,300,box)
    assert g.update(.07,340,box).state=='CAUTION'
    assert g.update(.14,None,None,False).mm is None
    assert g.update(.21,400,box).state=='INIT'
    print('PASS: reset, target change, dropout, gap, invalid input, jump, low support, duplicate timestamp')

def main():
    tests();data=records();stats=[];traces=[];evt=[];times={m:[] for m in METHODS};matrix={}
    for key,seq in data.items():
        table={m:apply(seq,m,times[m]) for m in METHODS};matrix[key]=table
        for m,out in table.items():
            assert out[:45]==apply(seq[:45],m)
            stats.append(metrics(key,m,seq,out))
            if key=='AXIS':
                cross=transitions(seq,[r.mm for r in out]);base=transitions(seq,[s.z for s in seq])
                for (a,d,k,t),(_,_,_,raw) in zip(cross,base):
                    evt.append(dict(method=m,start=a,direction=d,threshold=k,raw_s=raw,output_s=t,delay_ms=round((t-raw)*1000,3) if t is not None and raw is not None else None))
        for i,s in enumerate(seq):
            traces.append(dict(run=key,frame=s.frame,ts_ns=s.ts,t=s.t,box=json.dumps(s.box),support=s.support,**{m:r[i].mm for m,r in table.items()},D5_reason=table['D5'][i].reason,D6_state=table['D6'][i].state,D6_reason=table['D6'][i].reason,D7_state=table['D7'][i].state,D7_reason=table['D7'][i].reason,D7_candidate_mm=table['D7'][i].mm if table['D7'][i].state=='OUTPUT' else None))
    # D7 candidate versus its display curve. This is a screening flag, NOT a motor interface.
    axis=data['AXIS'];candidates=[r.mm if r.state=='OUTPUT' else None for r in matrix['AXIS']['D7']]
    for (a,d,k,t),(_,_,_,raw) in zip(transitions(axis,candidates),transitions(axis,[s.z for s in axis])):
        evt.append(dict(method='D7_flagged_output_only',start=a,direction=d,threshold=k,raw_s=raw,output_s=t,delay_ms=round((t-raw)*1000,3) if t is not None and raw is not None else None))
    syn=list(synthetic());write('traces.csv',traces);write('metrics.csv',stats);write('crossings.csv',evt);write('synthetic.csv',syn)
    summaries=[]
    for m in METHODS:
        short=[r for r in stats if r['method']==m][:6];cross=[e['delay_ms'] for e in evt if e['method']==m and e['delay_ms'] is not None]; used=times[m]
        su=dict(method=m,mean_sd_mm=st.mean(r['sd'] for r in short),outputs=sum(r['outputs'] for r in short),eligible=sum(r['eligible'] for r in short),pairs=sum(r['pairs'] for r in short),gt10=sum(r['gt10'] for r in short),max_step_mm=max(r['max_step'] for r in short),spread40_mm=float(np.ptp([r['median'] for r in short[3:]])),matched=len(cross),median_delay_ms=st.median(cross) if cross else None,max_delay_ms=max(cross,default=None),step_mean_us=st.mean(used),step_p95_us=float(np.percentile(used,95)))
        summaries.append(su);print(m,' '.join(f'{k}={v:.3f}' for k,v in list(su.items())[1:] if v is not None))
    write('summary.csv',summaries)
    assert all(not row['D7_candidate_mm'] for row in traces if row['D7_state']!='OUTPUT')
    assert all(row['D7'] is None for row in traces if row['D0'] is None)
    assert len([r for r in traces if r['run']=='FAIL' and r['D0'] is None])==2401
    assert all(r['false_accept_spike']==0 for r in syn if r['method']=='D7' and r['scenario']=='spike')
    assert all(r['response90_ms'] is not None and r['response90_ms']<=150 for r in syn if r['method']=='D7' and r['scenario'] in ('ramp_fixed','slow_fixed','reverse'))
    print('rows' ,len(traces),'synthetic',len(syn));print('PASS: causal prefix, no output without input')
if __name__=='__main__':main()
