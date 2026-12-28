from evaluate import *

def main(scale=False):
    data=[];frames=[]
    for name,d in zip(['lateral_long','lateral_short','axial'],sorted((ROOT/'results/v15_5b').glob('20261223*B*'))):
        meta=read(d/'protocol.json');rows=csvread(d/'frames.csv');n=len(rows)
        ims=np.memmap(d/'rgb.u8',mode='r',dtype='uint8').reshape((n,*meta['rgb_shape']))
        zs=np.memmap(d/'z.f32',mode='r',dtype='float32').reshape((n,*meta['z_shape']))
        f=Recovery(Options(multiscale=scale));f.select(int(rows[0]['ts_ns']),cv.cvtColor(ims[0],cv.COLOR_RGB2GRAY),zs[0],meta['roi'])
        res=[]
        for i in range(1,n):
            r=rows[i];e=f.update(int(r['ts_ns']),cv.cvtColor(ims[i],cv.COLOR_RGB2GRAY),zs[i]);old=json.loads(r['box'])
            res.append(dict(seq=name,frame=i+1,ts=r['ts_ns'],t_s=r['sec'],old=r['state'],state=e.state,output=e.box is not None,old_output=old is not None,iou=iou(e.box,old) if old and e.box else None,reason=e.reason,votes=e.votes,box=e.box,old_box=old))
        frames.extend(res);both=[r for r in res if r['iou'] is not None];counts=Counter(r['state'] for r in res)
        summary=dict(seq=name,source=d.name,n=len(res),legacy=sum(r['old_output'] for r in res),v156=counts['LOCK'],common=len(both),aligned=sum(r['iou']>=.6 for r in both),only_new=sum(r['output'] and not r['old_output'] for r in res),restored=sum(r['reason']=='restored' for r in res),first_reselect_s=next((r['t_s'] for r in res if r['state']=='RESELECT'),None));print(summary);data.append(summary)
    prefix='scale_' if scale else ''
    write(prefix+'movement.csv',data);write(prefix+'motion_frames.csv',frames)
if __name__=='__main__':main('scale' in sys.argv)
