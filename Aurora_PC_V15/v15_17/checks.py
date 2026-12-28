"""Offline selection and recovery invariants; no SDK."""
from replay import *
from v15_16.bridge import Bridge
from v15_11.evaluate import Stabilizer
from copy import deepcopy

def check():
    cv.setNumThreads(1);scores=[];sources=data.cohort()
    tr=Smart();_,sel,ts,frames,_=data.load(sources[3]);t,g,z,box=sel
    click=(216,66)
    def reject(test,im,depth,request):
        try:tr.select(t,im,depth,request)
        except ValueError as e:
            assert not tr.model and tr.state=='IDLE' and not tr.selection
            scores.append(dict(test=test,result=str(e)));return
        raise AssertionError(test)
    tr.select(*sel[:3],click)
    for i,(gray,d) in enumerate(frames[:12]):
        e=tr.update(ts[i],gray,d)
        if i<9:assert not e.box and not e.depth_m and tr.state=='PREVIEW'
    assert tr.state=='LOCK';scores.append(dict(test='causal_warmup',result=tr.steps))
    reject('missing_z',g,None,click);reject('sparse_click',g,np.zeros_like(z),click)
    reject('flat',np.full_like(g,85),z,click);reject('tiny',g,z,(210,60,219,69));reject('outside',g,z,(-1,65))
    reject('wall',g,np.full_like(z,.40),click)
    mix=z.copy();mix[:,216:]=.7;reject('edge',g,mix,click)
    dual=np.zeros_like(z);dual[44:89,185:210]=.4;dual[44:89,214:239]=.4
    reject('two_objects',g,dual,(169,39,242,94))
    tr.select(t,g,z,click);assert tr.update(t+500000000,g,z).state=='RESELECT'
    assert tr.update(t+580000000,g,z).state=='RESELECT';scores.append(dict(test='time_gap',result='RESELECT'))
    tr.select(t,g,z,click)
    try:tr.update(t,g,z);raise AssertionError('duplicate ts')
    except ValueError:scores.append(dict(test='duplicate_timestamp',result='rejected'))
    for i in range(20):
        e=tr.update(ts[i],np.zeros_like(g),np.zeros_like(z));assert e.box is e.depth_m is None
    assert tr.state=='RESELECT';scores.append(dict(test='no_preview_target',result=tr.state))
    # Changing samples after commit cannot affect which candidate won.
    a=Smart();a.select(*sel[:3],click)
    for i in range(10):a.update(ts[i],*frames[i])
    b=deepcopy(a);win=a.selection.copy()
    for i in range(10,28):
        a.update(ts[i],*frames[i]);e=b.update(ts[i],np.zeros_like(g),np.zeros_like(z));assert not e.box
    assert a.selection==b.selection==win;scores.append(dict(test='no_reselection',result='frozen'))
    # More difficult manual requests: invalid-centre clicks cannot use box fallback.
    s=sources[5];m,sel,ts,frames,live=data.load(s);x,y,r,b=m['roi'];u=(x+r)//2;v=(y+b)//2
    for off in [-4,0,4]:reject('invalid_click_'+str(off),sel[1],sel[2],(u+4,v+off))
    write('checks',scores);print('PASS',scores)
if __name__=='__main__':check()
