"""Constructed stress tests, real first-frame texture with controlled copies. Not camera evidence."""
from evaluate import *

def cases():
    clip=sorted(F06.glob('occlusion_*/raw.npz'))[1];a=np.load(clip);g=cv.cvtColor(a['rgb'][0],cv.COLOR_RGB2GRAY)[54:76,210:234];z=a['z_m'][0,54:76,210:234]
    x=58;y=36;box=(x,y,x+24,y+22);flat=np.full((94,148),90,np.uint8);depth=np.zeros(flat.shape,np.float32);blank=(flat,depth)
    def scene(locations,partial=False):
        im=flat.copy();d=depth.copy()
        for dx,mode in locations:
            reg=np.s_[y:y+22,x+dx:x+dx+24];im[reg]=g
            if mode=='partial':im[reg][:,10:]=20;d[reg]=z
            elif mode=='diff':d[reg]=z+.17
            elif mode=='unknown':d[reg]=0
            else:d[reg]=z
        return im,d
    plain=scene([(0,'real')]);f=Recovery();cores=f.select(0,*plain,box);c=cores[0]
    partial=scene([(0,'real')]);k=c.image.shape[0];partial[0][y+c.y:y+c.y+k,x+c.x:x+c.x+k]=30
    for scenario in ['still','absent','back0.5','back1','back2','back3','back4','back7','weak_core','depth_missing','clone_far','clone_same','two_tied','brief_clone','two_cycles','slow_move','slow_stop','depth_return']:
        imgs=[];zs=[];gt=[];periods=[];dur=float(scenario[4:]) if scenario.startswith('back') else 1.5
        for i in range(155):
            im,d=plain;expected=0
            if scenario=='still':pass
            elif scenario=='slow_move':
                expected=min(34,i//3);im,d=scene([(expected,'real')])
            elif scenario=='weak_core' and 18<=i<80:im,d=partial
            elif scenario=='weak_core':pass
            elif scenario=='absent' and i>=18:im,d=blank;expected=None
            elif 18<=i<18+round(14*dur) or (scenario=='two_cycles' and 76<=i<114):im,d=blank;expected=None
            elif i>=18+round(14*dur):
                if scenario=='depth_missing':im,d=scene([(0,'unknown')]);expected=0
                elif scenario=='depth_return' and i<52:im,d=scene([(0,'unknown')]);expected=0
                elif scenario in ('clone_far','clone_same','two_tied','brief_clone'):
                    expected=None
                    if scenario=='two_tied':im,d=scene([(-14,'real'),(14,'real')])
                    elif scenario=='brief_clone' and i>=41:im,d=blank
                    else:im,d=scene([(0,'diff' if scenario=='clone_far' else 'real')])
                elif scenario.startswith('back'):expected=12;im,d=scene([(12,'real')])
                elif scenario=='slow_stop':expected=6;im,d=scene([(6,'real')])
            if scenario=='absent' and i>=18:im,d=blank;expected=None
            imgs.append(im);zs.append(d);gt.append(None if expected is None else (x+expected,y,x+expected+24,y+22))
        yield scenario,np.arange(len(gt),dtype='int64')*71428571,imgs,zs,box,gt

def main():
    results=[]
    for name,ts,frames,z,box,gt in cases():
        for tag,opt in variants.items():
            es,cores,_,_=run(ts,frames,z,box,opt);correct=[i for i in range(1,len(es)) if es[i].box and iou(es[i].box,gt[i])>=.60];false=[i for i in range(1,len(es)) if es[i].box and i not in correct];hits=[i for i,e in enumerate(es) if e.reason=='restored'];n=sum(b is not None for b in gt[1:]);r=dict(case=name,method=tag,expected_output=n,correct=len(correct),false_lock=len(false),pauses=len(gt)-1-len(correct)-len(false),restore_events=len(hits),last=es[-1].state,reason=es[-1].reason);results.append(r)
            if tag=='full':print(r)
    write('stress.csv',results)
    def row(name):return next(r for r in results if r['case']==name and r['method']=='full')
    assert all(row(name)['false_lock']==0 for name in ['absent','two_tied','brief_clone','clone_far'])
    assert row('depth_missing')['last']=='RESELECT' and row('back7')['last']=='RESELECT'
    assert row('two_cycles')['restore_events']==2 and row('slow_move')['correct']==154
    assert all(row('back'+v)['last']=='LOCK' for v in ('0.5','1','2','3','4'))
    assert row('clone_same')['false_lock']>0  # known indistinguishability control
    for name in ['absent','two_tied','brief_clone','clone_far','slow_move','back3']:
        rr=next(r for r in results if r['case']==name and r['method']=='scale')
        assert rr['false_lock']==0
        if name in ('slow_move','back3'):assert rr['last']=='LOCK'
    f=Recovery();a=np.zeros((60,60),np.uint8);d=np.ones_like(a,dtype='float32')
    for bad in [None,d,d*0]:
        try:f.select(0,a,bad,(5,5,40,40))
        except ValueError:pass
        else:raise AssertionError('untextured')
    _,ts,ims,z,box,gt=next(cases());f.select(0,ims[0],z[0],box)
    try:f.update(0,ims[0],z[0])
    except ValueError:pass
    else:raise AssertionError('bad ts')
    assert f.update(1_000_000_000,ims[0],z[0]).state=='RESELECT'
    print('PASS: synthetic checks; same-depth identical substitution remains unresolved')
if __name__=='__main__':main()
