import itertools
"""Audit captured C-series rows, no camera or write to any source directory."""
from v156c_audit_replay import *
import statistics as st
expected={'C01':'A_VISIBLE','C02':'A_MOVED_VISIBLE','C04':'EMPTY_VISIBLE','C05':'B_VISIBLE'}
def first(x,n=1):return next((k for k in range(len(x)-n+1) if all(x[k:k+n])),None)
summary=[];details=[];events=[];transitions=[];checks=[];snapshots=[];nested=[]
for i,f in enumerate(paths):
    p=f.parent;meta,r,ts,im,d=get(f);n=len(r);case=meta['case'];key=f'{i//4+1}-{case}';assert case==list(expected)[i%4] and meta['planned_s']==3 and meta['state']=='COMPLETE' and not meta['simulated']
    assert n==len(ts)==meta['frames']==meta['persisted'] and np.all(np.diff(ts)>0)
    assert all(int(x['ts_ns'])==t and int(x['frame'])==j+1 and x['trial_id']==p.name and int(x['selection'])==meta['selection'] for j,(x,t) in enumerate(zip(r,ts)))
    marks=[json.loads(line) for line in (p/'events.jsonl').read_text('utf8').splitlines()];assert marks==meta['events']
    assert all(e['trial_id']==p.name and int(ts[e['frame']-1])==e['ts_ns'] for e in marks)
    valid=[e for e in marks if e['accepted']];assert [e['event'] for e in valid]==['TRIAL_START','COVER_CUE','UNCOVER_CUE','PENDING',expected[case],'TRIAL_END']
    events.extend([dict(key=key,**e) for e in marks]);confirm=valid[-2]['frame']-1;assert confirm==meta['confirmation_frame']-1;post=(ts[-1]-ts[confirm])/1e9;assert post>=6
    t=np.array([float(x['arrival_s']) for x in r]);x,y,b,h=meta['roi'];g=np.array([cv.cvtColor(a,cv.COLOR_BGR2GRAY) for a in im]);patch=g[:,y:h,x:b];initial=np.load(p/'selection.npz');ref0=cv.cvtColor(initial['bgr'],cv.COLOR_BGR2GRAY)[y:h,x:b]
    ref=np.median(patch[:20],axis=0).astype('uint8');tail=np.median(patch[-14:],axis=0).astype('uint8');cov=((d[:,y:h,x:b]>=.25)&(d[:,y:h,x:b]<=.60)).mean((1,2))
    basecorr=np.array([cv.matchTemplate(v,ref0,cv.TM_CCOEFF_NORMED)[0,0] for v in patch]);assert np.allclose(basecorr,[float(w['similarity']) for w in r],atol=1e-4)
    sim=[];match=[];delta=[];coverage=[];last=[]
    for a,v,z in zip(g,patch,d):
        sim.append(float(cv.matchTemplate(v,ref,cv.TM_CCOEFF_NORMED)[0,0]));last.append(float(cv.matchTemplate(v,tail,cv.TM_CCOEFF_NORMED)[0,0]));heat=cv.matchTemplate(a[y-30:h+30,x-64:b+64],ref,cv.TM_CCOEFF_NORMED);_,peak,_,(u,w)=cv.minMaxLoc(heat);dx,dy=u-64,w-30;delta.append((dx,dy));match.append(peak);dd=z[y+dy:h+dy,x+dx:b+dx];coverage.append(((dd>=.25)&(dd<=.60)).mean())
    sim=np.array(sim);match=np.array(match);coverage=np.array(coverage);last=np.array(last);release=valid[2]['frame'];idx=np.arange(n)
    if case=='C01':signal=(sim>=.90)&(cov>=.65)
    elif case=='C02':signal=(match>=.85)&(coverage>=.65)
    elif case=='C04':signal=(last>=.9)&(cov<.05)
    else:signal=(last>=.9)&(cov>=.65)
    back=first((idx>=release)&signal,3);assert back is not None
    occluded=first((idx>=valid[1]['frame'])&(cov<.2),2)
    entry=dict(key=key,trial=p.name,session=p.parent.name,frames=n,post_frames=n-confirm-1,post_s=round(post,4),first_changed_s=round(t[occluded],3) if occluded is not None else None,scene_proxy_frame=back+1,scene_proxy_s=round(t[back],3),confirm_s=round(t[confirm],3),cue_s=round(valid[2]['t_s']-valid[1]['t_s'],3),max_gap_ms=round(np.max(np.diff(ts))/1e6,2),end_dx=float(np.median([x[0] for x in delta[-14:]])),end_dy=float(np.median([x[1] for x in delta[-14:]])),tail_fixed_near_pct=round(100*cov[-14:].mean(),1))
    for k in 'BC':
        states=np.array([v[k+'_state'] for v in r]);locked=states=='LOCK';cand=np.array([bool(v[k+'_candidate_mm']) for v in r]);reason=[v[k+'_reason'] for v in r];loss=first(~locked);assert loss is not None
        assert not np.any(cand&~locked) and not np.any(cand&np.array([v[k+'_d7']!='OUTPUT' for v in r]))
        res=[j for j,v in enumerate(reason) if v=='restored'];to=first(states=='RESELECT');stable=first(locked&(idx>=back),3);zok=first(locked&cand&(idx>=back),3)
        for j in res:assert min(int(r[j][k+'_votes']),int(r[j][k+'_depth_votes']))>=3 and int(r[j][k+'_hits'])>=4
        seq=[]
        for state,vals in itertools.groupby(range(n),key=lambda j:states[j]):
            vals=list(vals);q=vals[0];seq.append((state,vals));transitions.append(dict(key=key,version=k,frame=q+1,sec=t[q],state=state,reason=reason[q],frames=len(vals),box=r[q][k+'_box'],votes=r[q][k+'_votes'],depth_votes=r[q][k+'_depth_votes'],confirmations=r[q][k+'_hits']))
        hist=[ast.literal_eval(v[k+'_box']) for v in r[loss-24:loss]];drift=max(math.dist(a[:2],hist[-1][:2]) for a in hist);hist_valid=sum(bool(v[k+'_z_m']) for v in r[loss-24:loss]);
        elapsed=lambda j:round((int(ts[j])-int(ts[back]))/1e6,1) if j is not None else None
        stats=dict(loss_s=round(t[loss],3),pre24_drift=round(drift,2),pre24_z=hist_valid,timeout_s=round(t[to],3) if to else None,after_loss=n-loss,after_locks=int(locked[loss:].sum()),after_candidates=int(cand[loss:].sum()),restore_count=len(res),first_restored_s=round(t[res[0]],3) if res else None,first_restored_frame=res[0]+1 if res else None,first_streak=next((len(vals) for state,vals in seq if state=='LOCK' and vals[0]>loss),0),last_restored_s=round(t[res[-1]],3) if res else None,final_streak=len(seq[-1][1]) if locked[-1] else 0,final=states[-1],post_lock=int(locked[confirm+1:].sum()),post_candidates=int(cand[confirm+1:].sum()),scene_search_frames=int(sum(states[back:]=='SEARCH')),scene_lock_ms=elapsed(stable+2) if stable is not None else None,scene_depth_ms=elapsed(zok+2) if zok is not None else None,pre_confirm_locks=int(sum(locked[loss:confirm+1])),pre_confirm_candidates=int(sum(cand[loss:confirm+1])))
        assert stats['post_lock']==meta['audit'][k]['post_lock'] and stats['post_candidates']==meta['audit'][k]['post_candidate'] and len(res)==meta['audit'][k]['restorations']
        entry.update({k+'_'+a:v for a,v in stats.items()})
    print(key,n,'post',n-confirm-1,'scene',entry['scene_proxy_s'],delta[back], 'loss',entry['C_loss_s'],'drift',entry['C_pre24_drift'],'timeout',entry['C_timeout_s'],'search after scene',entry['C_scene_search_frames'],'first lock run',entry['C_first_streak'],'final',entry['C_final_streak'],'latencies',[(entry[m+'_scene_lock_ms'],entry[m+'_scene_depth_ms']) for m in 'BC'],'neg',entry['C_after_candidates']);summary.append(entry)
    for j,v in enumerate(r):details.append(dict(key=key,**v,pre_ncc=sim[j],tail_ncc=last[j],peak=match[j],dx=delta[j][0],dy=delta[j][1],fixed_cov=cov[j],shifted_cov=coverage[j],post_confirm=j>confirm))
    for j in [12,occluded+5 if occluded is not None else 65,back,confirm,n-1]:assert np.isfinite(g[j]).all()
    nested.append((key,t,r,back,confirm))
    if case=='C02':
        v=[13,back,entry['C_first_restored_frame']-1 if entry['C_first_restored_frame'] else min(n-1,back+10),151 if i==5 else confirm,n-1]
        snapshots.append((key,meta['roi'],[(j+1,t[j],g[j,22:113,138:301],r[j]) for j in v]))
write('summary.csv',summary);write('transitions.csv',transitions);write('events.csv',events);write('frames.csv',details)
print('Totals',len(events),len(details),sum(s['post_frames'] for s in summary),sum(s['C_after_loss'] for s in summary if s['key'][-1] in '45'))
