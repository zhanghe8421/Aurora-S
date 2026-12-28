"""Controlled perturbations of a real texture. Synthetic, not Aurora trials."""
from inputs import *
from v15_8.spatial import tracker
from v15_7.stress import iou
from concurrent.futures import ProcessPoolExecutor

def simulate(name):
    cv.setNumThreads(1)
    s=sources()[9];p=ROOT/s['path'];x,y,r,b=read(p/'trial.json')['roi'];w=r-x;h=b-y
    with np.load(p/'selection.npz') as a:patch=cv.cvtColor(a['bgr'],cv.COLOR_BGR2GRAY)[y:b,x:r]
    def scene(items):
        g=np.full((100,152),90,np.uint8);z=np.zeros(g.shape,'f');box=None
        for dx,scale,depth in items:
            a=round(w*scale);c=round(h*scale);u=76+dx-a//2;v=50-c//2;box=(u,v,u+a,v+c)
            g[v:v+c,u:u+a]=cv.resize(patch,(a,c),interpolation=cv.INTER_LINEAR if scale>=1 else cv.INTER_AREA);z[v:v+c,u:u+a]=depth
        return g,z,box
    base=scene([(0,1,.45)]);blank=scene([]);near=scene([(6,1.2,.375)]);bad=scene([(6,1.,.375)]);missing=scene([(0,1,0)])
    choices={'return':base,'near':near,'away':scene([(-5,.8,.5625)]),'absent':blank,'wrong_scale':bad,'wrong_direction':scene([(0,.85,.375)]),'missing':missing,'far_clone':scene([(0,1,.62)]),'two_equal':scene([(-19,1.2,.375),(19,1.2,.375)]),'same_clone':base,'scaled_clone':near,'brief':near,'late':base,'short_dropout':missing,'long_dropout':missing}
    results=[]
    for k in ('C','V15.7','strict','no_scale','no_temporal','V15.8'):
        model=tracker(k);model.select(0,*base);wrong=right=can=restores=0;first=None
        for i in range(1,114):
            t=i*71428571;back=14+(98 if name=='late' else 42);frame=base;truth=base[2]
            if name.endswith('dropout'):
                if 14<=i<(18 if name=='short_dropout' else 114):frame=missing
            elif 14<=i<back:frame=blank;truth=None
            elif i>=back:
                frame=choices[name] if name!='brief' or i<back+2 else blank
                truth=frame[2] if name in ('near','away','return','late','missing') else None
            e=model.update(t,*frame[:2]);restores+=int(e.reason.startswith('restored'))
            if e.state!='LOCK':assert e.box is None and e.depth_m is None
            if k=='V15.8' and e.reason.startswith('restored'):
                assert e.depth_m is not None and min(e.depth_votes,e.votes)>=3 and e.confirmations>=4
            if i<14:continue
            if e.box:
                if iou(e.box,truth)<.6:wrong+=1;can+=int(e.depth_m is not None)
                else:right+=1
                if first is None:first=i
        results.append(dict(case=name,method=k,evaluated=100,correct=right,wrong=wrong,wrong_with_z=can,pause=100-right-wrong,restorations=restores,first=first,end=e.state))
    return results
if __name__=='__main__':
    names='return near away absent wrong_scale wrong_direction missing far_clone two_equal same_clone scaled_clone brief late short_dropout long_dropout'.split()
    with ProcessPoolExecutor(max_workers=5) as pool:res=[x for batch in pool.map(simulate,names) for x in batch]
    write('synthetic.csv',res)
    for name in names:print(name,[(a['method'],a['correct'],a['wrong'],a['end']) for a in res if a['case']==name and a['method'] in ('V15.7','no_scale','V15.8')])
    for a in res:
        if a['method']!='V15.8':continue
        if a['case'] in ('wrong_scale','wrong_direction','absent','far_clone','two_equal','brief','late','missing'):assert not a['wrong'] and not a['restorations'],a
        if a['case'] in ('return','near'):assert a['end']=='LOCK' and not a['wrong'],a
        if a['case']=='long_dropout':assert a['end']!='LOCK'
        if a['case']=='same_clone':assert a['wrong']>0
