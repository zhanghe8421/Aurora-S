"""Paired pause postmortem. This scorer never influences the decision module."""
from collections import Counter,defaultdict
from statistics import median
from v15_2_eval import OUT,read,save


def audit():
    pauses={}; trials=defaultdict(list)
    for row in read(OUT/'trace.csv'):
        keys=tuple(row[k] for k in ('split','seq','s','target'))
        trials[keys].append(row)
        if row['start']:
            p=pauses.setdefault((*keys,row['start']),dict(zip(('split','seq','s','target','start'),(*keys,row['start']))))
            for policy in ('mean3','guard'):
                if row[policy] and policy not in p:
                    p[policy]=row[policy+'_tag'];p[policy+'_t']=row['t']
                    p[policy+'_id']=row[policy];p[policy+'_follow']=row[policy+'_follow']
    pairs=[]
    for k,p in pauses.items():
        for policy in ('mean3','guard'):
            p.setdefault(policy,'skip')
            for field in ('_t','_id','_follow'):p.setdefault(policy+field,'')
        p.update(prior_lock='',v15_correct_after='',remaining='',guard_target_present='')
        if p['guard']!='skip':
            tt=int(p['guard_t']); history=trials[k[:4]]
            earlier=[r for r in history if int(r['t'])<int(p['start']) and r['state']=='LOCK']
            p['prior_lock']=earlier[-1]['base'] if earlier else 'seed'
            p['remaining']=int(history[-1]['t'])-tt
            p['guard_target_present']=next(int(r['eligible']) for r in history if int(r['t'])==tt)
            lag=next((int(r['t'])-tt for r in history if int(r['t'])>tt and r['state']=='LOCK' and r['base']=='ok'),None)
            p['v15_correct_after']=lag if lag is not None else 'not_seen'
        pairs.append(p)
    save('paired_episodes',pairs)
    for split in ('main','earlier'):
        subset=[p for p in pairs if p['split']==split]
        print(split,len(subset),Counter((p['mean3'],p['guard']) for p in subset))
        for tag in ('ok','wrong','unknown'):
            a=[p for p in subset if p['guard']==tag]
            lags=[p['v15_correct_after'] for p in a if isinstance(p['v15_correct_after'],int)]
            print(tag,len(a),'prior',Counter(p['prior_lock'] for p in a),'original available',sum(p['guard_target_present'] for p in a),'V15 locked later',len(lags),'median lag',median(lags) if lags else None,'stable5',sum(p['guard_follow']=='OOOOO' for p in a),'wrong5',sum(p['guard_follow']=='WWWWW' for p in a))


def tank_regression():
    import tank_eval as tank
    scores=[]
    for name,items,fps in [('legacy_tank',tank.tank(),30)]+[('scale_'+str(s),tank.scale_scene(s),25) for s in (8,20,31)]+[('decoy',tank.scale_scene(8,True),25)]:
        pair,_=tank.score(name,list(items),fps);old,new=pair
        assert not new['off'] and not new['hidden_out'] and new['correct']>=old['correct'] and new['recover_ms'] is not None
        if name!='legacy_tank':assert new['correct']>=150 and new['hidden_hold']==25 and new['recover_ms']<=80
        scores.extend(pair)
    save('tank_regression',scores)

if __name__=='__main__':
    audit();tank_regression()
