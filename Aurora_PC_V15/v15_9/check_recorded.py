"""Offline integration replay on complete historical D04/D08/D09. Never change source data."""
from pathlib import Path
import sys, json, csv
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_8.protocol import verify_archive as verify_old
from v15_9.bench import Trio, filter_depth
from v15_9.protocol import BUILD,TAGS,CASES,summarize,save,versions,verify_archive

OUT=ROOT/'results/v15_9/workbench'
SOURCE=ROOT/'runs/20261224_164326_103694_9079380a32_V158_LIVE'

def replay(path, historical=True):
    meta=json.loads((path/'trial.json').read_text('utf8'))
    assert not meta['simulated'] and (meta['state']=='COMPLETE' or meta.get('reason') in ('POSSIBLE_TAKEOVER','INSUFFICIENT_SEARCH')) and meta['case'] in CASES
    old=(verify_old if historical else verify_archive)(path,meta)
    with np.load(path/'selection.npz') as seed:trio=Trio(dict(seed),meta['roi'],meta['selection'])
    dims=json.loads((path/'layout.json').read_text('utf8'))
    images=np.memmap(path/'frames.bgr',mode='r',dtype='u1').reshape(len(old),*dims['bgr_shape'])
    depths=np.memmap(path/'depth.f32',mode='r',dtype='<f4').reshape(len(old),*dims['depth_shape'])
    rows=[]
    for i,r in enumerate(old):
        f=SimpleNamespace(ts=int(r['ts_ns']),raw=images[i],preview_depth=filter_depth(depths[i]),outcomes={})
        trio.process(f,0)
        for k in (('C','V15.8') if historical else TAGS):
            for field in ('ts_ns','state','reason','box','z_m','candidate_mm','re_losses','votes','depth_votes','hits','d7'):
                key=k+'_'+field;v=f.dual[key]
                assert r[key]==('' if v is None else str(v)),(path,i,key,r[key],v)
        rows.append(dict(frame=i+1,ts_ns=f.ts,**f.dual))
    stats=summarize(rows,meta)
    for k in TAGS:
        z=[float(r[k+'_z_m']) for r in rows[meta['confirmation_frame']:] if r[k+'_z_m'] is not None]
        stats[k]['post_z_mm']=round(float(np.median(z))*1000,1) if z else None
    return dict(state=meta['state'],reason=meta['reason'],trial=str(path.relative_to(ROOT)),frames=len(rows),case=meta['case'],confirmed=meta['confirmation_frame'],audit=stats)

if __name__=='__main__':
    historic='--live-archives' not in sys.argv
    paths=SOURCE.glob('D*/trial.json') if historic else (ROOT/'runs').glob('*_V159_LIVE/D*/trial.json')
    res=[];pending=[]
    for p in sorted(paths):
        m=json.loads(p.read_text('utf8'))
        if m['case'] not in CASES:continue
        if m['state']!='COMPLETE' and m.get('reason') not in ('POSSIBLE_TAKEOVER','INSUFFICIENT_SEARCH'):
            pending.append([p.parent.name,m['state'],m.get('reason')]);continue
        r=replay(p.parent,historic);res.append(r)
        print(r['case'],r['frames'],[(k,v['restored_frames'],v['post_lock'],v.get('active_s'),v['screen']) for k,v in r['audit'].items()])
    if historic:assert [r['case'] for r in res]==list(CASES)
    assert res,'No complete recordings'
    save(OUT/('history.json' if historic else 'live_audit.json'),dict(build=BUILD,versions=versions(),historical=historic,trials=res,excluded=pending))
