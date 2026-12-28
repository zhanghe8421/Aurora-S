"""Read-only inspection of the supplemental E01 and E08 recordings; no hardware or GUI actions."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv,sys,json,os,math,hashlib
import numpy as np,cv2 as cv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_12.bench import Trio,filter_depth
from v15_12.protocol import verify_archive,check_row,summarize,versions,TAGS,NEW,save
from v15_12.videos import load,read,Overlay
from v15_11.foreground import Foreground
from v15_10.continuity import Continuity
SESSION=ROOT/'runs/20261226_134514_790536_8f09e59cf3_V1512_LIVE'
OUT=ROOT/'results/v15_12/supplement_134514'
IDS='E01_3fe27f145937 E01_005d369f5a63 E08_c2a82f186044 E08_082b13d57427'.split()
def table(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)

def depth_mid(z,roi):
    x,y,r,b=roi;cx,cy=(x+r)//2,(y+b)//2
    region=z[:,cy-8:cy+8,cx-8:cx+8];vals=[]
    for a in region:
        v=a[np.isfinite(a)&(a>=.22)&(a<=.55)]
        if len(v)>=128:vals.append(float(np.median(v))*100)
    return round(float(np.median(vals)),2) if vals else None,len(vals)

def audit(key):
    cv.setNumThreads(1);p=SESSION/key;m,rows,images,t,marks=load(p);case=m['case'];n=len(rows);conf=m['confirmation_frame'];ok=m['state']=='COMPLETE'
    assert not m['simulated'] and not m['control'] and m['versions']==versions() and m['planned_s']==(10 if case=='E01' else 12) and m['trial_id']==key
    assert read(SESSION/'session.json')['versions']==m['versions']
    assert [json.loads(line) for line in (p/'events.jsonl').read_text('utf8').splitlines()]==m['events']
    if ok:assert verify_archive(p,m)==rows and summarize(rows,m)==m['audit']
    else:assert m['reason']=='USER_ABORT' and conf is None
    assert (p/'depth.f32').stat().st_size==n*224*416*4
    depth=np.memmap(p/'depth.f32',mode='r',dtype='<f4',shape=(n,224,416))
    with (p/'video/index.csv').open(encoding='utf-8-sig') as f:idx=list(csv.DictReader(f))
    assert len(idx)==n and all(q['ts_ns']==r['ts_ns'] and q['frame']==r['frame'] and q['phase']==r['phase'] and q['event']==marks.get(i+1,'') for i,(q,r) in enumerate(zip(idx,rows)))
    video=read(p/'video/video.json');assert not video['simulated'] and video['trial']==key
    render=Overlay(m,images.shape[1:],n,marks);errors=[]
    for name in ('original','review'):
        cap=cv.VideoCapture(str(p/'video'/(name+'.mp4')),cv.CAP_FFMPEG);assert cap.isOpened();err=[]
        try:
            for i,im in enumerate(images):
                good,decoded=cap.read();assert good
                ref=im if name=='original' else render.draw(im,rows[i],t[i]);assert decoded.shape==ref.shape
                err.append(float(cv.absdiff(ref,decoded).mean()))
            assert not cap.read()[0]
        finally:cap.release()
        errors.append(round(max(err),3))
    with np.load(p/'selection.npz') as a:seed=dict(a)
    tr=Trio(seed,m['roi'],m['selection'],m['calibration'],m['extended']);assert not tr.errors
    for i,r in enumerate(rows):
        check_row(r);a=SimpleNamespace(ts=int(r['ts_ns']),raw=images[i],preview_depth=filter_depth(depth[i]),cal=m['calibration'],outcomes={})
        tr.process(a,int(r['skipped_total']))
        for k,v in a.dual.items():
            if not k.endswith('_ms'):assert r[k]==('' if v is None else str(v)),(case,i,k,r[k],v)
    h=m['automatic_hints'];ret=h['auto_visible'];loss=h['auto_lost'];ts=np.array([int(x['ts_ns']) for x in rows]);roi=m['profile']['selected']
    bef,c1=depth_mid(depth[:30],roi);aft,c2=depth_mid(depth[conf:],roi) if ok else (None,0)
    gate=[a for a in rows if a[NEW+'_competition']=='insufficient']
    sample=dict(case=case,trial=key,state=m['state'],reason=m['reason'],n=n,created=m['created'],seconds=round(float(t[-1]),3),cue_s=round(m['events'][2]['t_s']-m['events'][1]['t_s'],3),
                lost_hint=loss,visible_hint=ret,proxy_s=round(float(t[ret-1]-t[loss-1]),3) if ret and loss else None,confirm=conf,confirm_lag_s=round(float(t[conf-1]-t[ret-1]),3) if conf and ret else None,
                pre_cm=bef,pre_valid=c1,post_cm=aft,post_valid=c2,manual=m['roi'],corrected=roi,action=m['profile']['action'],coverage=round(m['profile']['coverage']*100,2),fill=round(m['profile']['fill']*100,2),quality=m['profile']['quality'],
                skipped=int(rows[-1]['skipped_total'])-int(rows[0]['skipped_total']),max_gap_ms=round(float(np.diff(t).max())*1000,3),pair_p95_ms=round(float(np.percentile([float(r['pair_ms']) for r in rows],95)),2),raw_mae=errors[0],review_mae=errors[1],
                tile_reject=len(gate),tile_pairs=dict(Counter(a[NEW+'_tile_votes']+'/'+a[NEW+'_tile_depth'] for a in gate)),link=Path(os.path.relpath(p/'video/play.html',OUT)).as_posix())
    variants=[]
    for k in TAGS:
        report=m['audit'].get(k,{});rest=report.get('restored_frames',[]);first=rest[0] if rest else None
        measured=[float(q[k+'_z_m'])*100 for q in rows[conf:] if q[k+'_z_m']] if ok else []
        variants.append(dict(trial=key,case=case,method=k,first=first,lag_s=round(float(t[first-1]-t[ret-1]),3) if first and ret else None,after_n=n-first+1 if first else None,post_z_cm=round(float(np.median(measured)),2) if measured else None,post_depth=len(measured),after_z=len([q for q in rows[first-1:] if q[k+'_z_m']]) if first else 0,**report))
    print(key,n,errors,flush=True)
    return sample,variants

from v15_13 import evaluate as v

def regression():
    src,pending=v.sources(); prior=list(v.records.rows(v.OUT/'trials.csv'))
    hashes=list(v.records.rows(v.OUT/'versions.csv'))
    def check():
        for row in hashes:assert hashlib.sha256((ROOT/row['file']).read_bytes()).hexdigest()==row['sha256'],row['file']
    check(); new=[r for r in src if r['trial'] in IDS]; assert {s['trial'] for s in new}==set(IDS[1:])
    detail=[];newstats=[]
    for r in new:
        stats,obs=v.job(r);newstats.extend(stats);detail.extend(obs)
        print([(q['trial'],q['method'],q['status'],q['changed'],q['selected']) for q in stats],flush=True)
    check();merged=prior+newstats
    assert len(merged)==2*len(src) and {(q['trial'],q['method'],int(q['n'])) for q in merged}=={(s['trial'],a,s['n']) for s in src for a in [v.OLD,v.NEW]}
    table('replay.csv',detail);table('regression.csv',merged);table('excluded.csv',pending);table('sources.csv',src);table('versions.csv',hashes)
    print('Regression index:',len(src),sum(r['n'] for r in src))

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=2) as pool:results=list(pool.map(audit,IDS))
    data=[x for x,_ in results];dec=[q for _,b in results for q in b]
    table('sessions.csv',data);table('algorithms.csv',dec)
    save(OUT/'audit.json',dict(trials=data,algorithms=dec));print('PASS',sum(a['n'] for a in data),sum(a['n'] for a in data if a['state']=='COMPLETE'))
    regression()
