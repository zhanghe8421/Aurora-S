from records import *
from v15_9.adaptive import tracker
from itertools import groupby
for s in sources():
    if s['key'] not in ('D04','D01-early'):continue
    sel,ts,im,d,rr=load(s);m=tracker();m.select(*sel);print(s['key'],m.inner);tr=[]
    for j,t in enumerate(ts):
        e=m.update(int(t),cv.cvtColor(im[j],cv.COLOR_BGR2GRAY),filter_depth(d[j]));tr.append((e,m.diag.copy()))
        if (s['key']=='D04' and j in (108,110,115,125,130,139,160,180,230,300)) or (s['key']=='D01-early' and j in (106,110,113,124,390,440,600)):print(j+1,e.state,e.reason,m.diag)
    print([(k,len(list(g))) for k,g in groupby(tr,lambda a:a[0].state)][:50]);print('restored',[(i+1,e.reason,e.box) for i,(e,_) in enumerate(tr) if e.reason.startswith('restored')]);print('repairs',sum(bool(a.get('repair')) for _,a in tr))
