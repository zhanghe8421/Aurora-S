from audit_153455 import *
from collections import Counter
from dataclasses import replace
from v15_6b.recovery import Recovery as Strict,robust_z

def first(mask):return next((i for i in range(len(mask)-2) if all(mask[i:i+3])),None)
def median(a):return round(float(np.median(a)),2) if len(a) else None

def review():
    tab=rows(OUT/'frames.csv');sm=rows(OUT/'summary.csv');notes=[];probes=[];episodes=[];views=[]
    for check in rows(OUT/'checks.csv'):
        key=check['key'];case=key[2:];p=S/check['trial'];m=read(p/'trial.json');a=[x for x in tab if x['key']==key];n=len(a);im,d=raw(p,n);ts=np.array([int(x['ts_ns']) for x in a]);release=m['events'][2]['frame'];live=next(x for x in sm if x['key']==key and x['method']=='C_live');loss=int(live['loss'])-1
        col=lambda name:np.array([float(x[name]) if x[name] else np.nan for x in a]);idx=np.arange(n);fixed=col('fixed_near');match=col('peak');cov=col('match_near');dz=col('match_mm');tail=col('tail_sim');sim=col('sim')
        signals={'C01':(sim>=.90)&(fixed>=.65),'C02':(match>=.85)&(cov>=.65),'C04':(tail>=.90)&(fixed<.05),'C05':(fixed>=.65)&(sim<.8)}
        back=first((idx>=release)&signals[case]);assert back is not None,key
        end=int(live['timeout'])-1 if live['timeout'] else n
        w=np.arange(back,min(back+12,end));print(key,'proxy',back+1,a[back]['arrival_s'],'timeout',end+1,'z',median(dz[:40]),median(dz[w]),'delta',median(col('dx')[w]),median(col('dy')[w]),'C',Counter(x['C_live_reason'] for x in a[back:end]))
        line=dict(key=key,proxy_frame=back+1,proxy_s=a[back]['arrival_s'],C_active_after_proxy=max(0,end-back),C_conflicts=sum(x['C_live_reason']=='depth_conflict' for x in a[back:end]),before_mm=median(dz[:40]) if case=='C02' else None,after_mm=median(dz[w]) if case=='C02' else None,dx=median(col('dx')[w]) if case=='C02' else None,dy=median(col('dy')[w]) if case=='C02' else None)
        for tag in ('C_live','V15.7_replay'):
            locked=np.array([x[tag+'_state']=='LOCK' for x in a]);candidate=np.array([bool(x[tag+'_candidate_mm']) for x in a]);ii=first((idx>=back)&locked);kk=first((idx>=back)&candidate)
            for k,q in [('lock',ii),('candidate',kk)]:line[tag+'_'+k+'3_ms']=round((ts[q+2]-ts[back])/1e6,1) if q is not None else None
            line[tag+'_locks_since_proxy']=int(locked[back:].sum());line[tag+'_active_since_proxy']=sum(x[tag+'_state']!='RESELECT' for x in a[back:])
        notes.append(line)
        for i,row in enumerate(a):
            if row['V15.7_replay_reason']!='restored_2d':continue
            stop=next((q for q in range(i,n) if a[q]['V15.7_replay_state']!='LOCK'),n);u,v,r,b=ast.literal_eval(row['V15.7_replay_box']);cropped=im[i,v:b,u:r];baseline=np.median(im[:20,v:b,u:r],axis=0);meanerr=np.mean(np.abs(cropped.astype(float)-baseline));cc=cv.matchTemplate(cv.cvtColor(cropped,cv.COLOR_BGR2GRAY),cv.cvtColor(baseline.astype('uint8'),cv.COLOR_BGR2GRAY),cv.TM_CCOEFF_NORMED)[0,0];depth=d[i,v:b,u:r]
            episodes.append(dict(key=key,start=i+1,end=stop,count=stop-i,first_s=row['arrival_s'],last_s=a[stop-1]['arrival_s'],box=(u,v,r,b),votes=row['V15.7_replay_votes'],depth_votes=row['V15.7_replay_depth_votes'],candidate=sum(bool(x['V15.7_replay_candidate_mm']) for x in a[i:stop]),cc_to_same_location_pre=round(float(cc),3),mean_abs_pixel_diff=round(float(meanerr),2),near_fraction=round(float(((depth>.25)&(depth<.6)).mean()),3),proxy_frame=back+1));print(episodes[-1])
        if case=='C02':
            model=tracker('C');ref=np.load(p/'selection.npz');g0=cv.cvtColor(ref['bgr'],cv.COLOR_BGR2GRAY);model.select(int(ts[0])-66666667,g0,ref['z_m'],m['roi']);
            for i in range(end):
                g=cv.cvtColor(im[i],cv.COLOR_BGR2GRAY);z=filter_depth(d[i]);e=model.update(ts[i],g,z)
                if i<back:continue
                elapsed=(int(ts[i])-model.lost)/1e9;old=model.opt;model.opt=replace(old,depth=False)
                try:cands,_=Strict._matches(model,g,z,elapsed)
                finally:model.opt=old
                if not cands:continue
                score,x,y,v,dv,depth,factor=cands[0];limit=max(.035,.09*model.z)+.006*min(elapsed,3);zs=[]
                for c in model.bank[factor][-1]:
                    u=x+c.x;t=y+c.y;k=len(c.image);zz=robust_z(z[t:t+k,u:u+k],old)
                    if zz is not None:zs.append(round((zz+(model.anchor-c.initial_z)/factor)*1000,1))
                probes.append(dict(key=key,frame=i+1,t_s=a[i]['arrival_s'],reason=e.reason,ref_mm=round(model.z*1000,1),limit_mm=round(limit*1000,1),x=x,y=y,scale=factor,score=round(score,4),appearance_votes=v,depth_votes=dv,all_core_mm=zs))
            print(probes[-2:])
    for name,data in [('proxies',notes),('suspects',episodes),('C02_probe',probes)]:write(name+'.csv',data)
if __name__=='__main__':review()
