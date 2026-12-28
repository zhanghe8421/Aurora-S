"""Read-only follow-up of the failure window. Do not reacquire automatically."""
from v15_5_review import BASE,read,obj,np,csv,ROOT
from v15_5_probe import cv,save_json,datetime
from fusion import depth_roi
from v15_5_console import filter_depth


def run():
    run=sorted(BASE.glob('*_track300s'))[-1]; short=sorted(BASE.glob('*_track270'))[-1]
    ui=sorted((ROOT/'runs').glob('*_V155_LIVE_UI_CHECK'))[-1];report=obj(ui/'live_ui_check.json')
    assert report['source']==run.name
    out=BASE/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_failure');out.mkdir()
    rows=read(run/'frames.csv');sel=obj(run/'selection.json');cal=obj(run/'session.json')['calibration']
    x,y,r,b=sel['roi']; w=r-x;h=b-y
    lost=next(i for i,a in enumerate(rows) if a['state']=='SEARCH');end=next(i for i,a in enumerate(rows) if i>lost and a['state']=='RESELECT')
    after=rows[end:];before=rows[:end]
    assert not any(a['box'] or a['range_m'] or a['az_deg'] or a['el_deg'] for a in after)
    def save(name,items):
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=items[0].keys());wr.writeheader();wr.writerows(items)
    save('event.csv',rows[max(0,lost-12):end+6]);scores=[]
    def gray(path):return cv.imdecode(np.fromfile(path,dtype=np.uint8),0)
    base=gray(run/'raw_1.png');ref=base[y:b,x:r]
    for path in sorted(run.glob('raw_*.png'),key=lambda p:int(p.stem.split('_')[-1])):
        j=int(path.stem.split('_')[-1]);frame=gray(path);z=np.load(run/f'z_{j}.npy')
        a=depth_roi(filter_depth(z),cal,sel['roi']);s=cv.matchTemplate(frame,ref,cv.TM_CCOEFF_NORMED)
        _,peak,_,(u,v)=cv.minMaxLoc(s); original=float(s[y,x]);s[max(0,v-h//3):v+h//3+1,max(0,u-w//3):u+w//3+1]=-1
        scores.append(dict(frame=j,original_score=original,peak=peak,dx=u-x,dy=v-y,rival=float(s.max()),margin=peak-float(s.max()),fixed_z=a.get('z_m')))
    save('sparse_matches.csv',scores)
    print('lost',rows[lost]['frame'],rows[lost]['sec'],'reselect',rows[end]['frame'],rows[end]['sec'],'before',len(before),'after',len(after))
    print('replica diagnostics: single scale full frame, not tracker outputs')
    for q in scores:print(q['frame'],q['dx'],q['dy'],*[round(q[k],3) for k in ('original_score','peak','rival','margin')])
    print(out)
if __name__=='__main__':run()
