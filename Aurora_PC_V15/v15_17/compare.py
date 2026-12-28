"""Recompute exact V16 perturbations, compare against V17 at the SAME input."""
from replay import *
from v15_16.bridge import Bridge
from v15_9.video import font,encode
from PIL import Image,ImageDraw
import ast


def shape(draw,box,left,color,width=3):
    if box:
        x,y,r,b=box
        draw.rectangle((left+3*(x-115),96+3*y,left+3*(r-115)-1,96+3*b-1),outline=color,width=width)

def render(s,tag,desc,rr,frames):
    key=s['key'];rec=next(q for q in rr if q['key']==key and q['variant']==tag)
    m,sel,ts,pairs,live=data.load(s);box=ast.literal_eval(rec['request']);cue=m['events'][1]['frame'];end=m['events'][2]['frame']
    base=Bridge();base.select(*sel[:3],box)
    _,ref=observe(base,pairs,ts,m['selection'],cue,s['proxy']-1,s['confirmed'],False)
    prior=next(q for q in rows(BASE/'stress.csv') if q['method']=='V15.16' and q['key']==key and q['variant']==tag)
    assert sum(a['state']=='LOCK' for a in ref[cue:end])==int(prior['locked'])
    cur=[q for q in frames if q['run']==rec['run']];assert len(cur)==len(ts)
    for q,t in zip(cur,ts):
        assert int(q['ts_ns'])==t
        q['box']=ast.literal_eval(q['box']) if q['box'] else None
    j=next(i for i in range(cue,end) if not ref[i]['box'] and cur[i]['box']);a=max(cue,j-15);b=min(end,j+55)
    rgb=np.memmap(ROOT/s['path']/'frames.bgr',mode='r',dtype='u1',shape=(len(ts),224,416,3))
    def draw(i,im):
        n=i+a;pic=Image.new('RGB',(1280,620),'#102837');d=ImageDraw.Draw(pic)
        d.text((16,12),f'{key}   {desc}   ·   两版同一输入框    /    实拍离线回放    第 {n+1} 帧    约 1/3 速',font=font(23),fill='white')
        for col,(name,obs) in enumerate([('V15.16',ref),('V15.17',cur)]):
            l=16+632*col;r=obs[n];color='#69e6bd' if r['box'] else '#ffbd85'
            state='锁定' if r['box'] else '暂停';z=f"{float(r['candidate'])/10:.1f} cm" if r['candidate'] else '距离暂缓'
            d.text((l,55),f'{name}     {state}      {z}',font=font(22),fill=color)
            crop=Image.fromarray(im[:148,115:317,::-1]).resize((606,444),Image.Resampling.NEAREST);pic.paste(crop,(l,96))
            if r['box']:shape(d,r['box'],l,color)
            else:d.rectangle((l,96,l+605,539),outline=color,width=3)
        d.text((16,563),'同位置放大 3 倍。绿色为追踪框，橙色为暂停；两版距离均为 D7 候选，不代表已核实身份。',font=font(19),fill='#c6ddeb')
        if n==j:pic.save(OUT/(key+'.png'))
        return np.asarray(pic)[:,:,::-1].copy()
    info=encode(OUT/(key+'.mp4'),(1280,620),round((b-a-1)/((ts[b-1]-ts[a])*3e-9),3),rgb[a:b],draw)
    print(key,tag,a+1,b,info,flush=True)
    return dict(key=key,tag=tag,first=a+1,last=b,screenshot=j+1,box=box,selected=rec['selected'],before=prior['locked'],after=rec['locked'],frames=info['frames'])

def overview(rr):
    pic=Image.new('RGB',(1320,494),'#102837');d=ImageDraw.Draw(pic)
    for i,key in enumerate(TARGET):
        trials=[q for q in rr if q['key']==key and (q['variant']=='click' or q['variant'].startswith('point'))]
        assert len(trials)==9
        chosen=next(q for q in trials if q['variant']=='click');box=ast.literal_eval(chosen['selected']);orig=ast.literal_eval(next(q['request'] for q in rr if q['variant']=='box' and q['key']==key))
        with np.load(data.SESSION/chosen['trial']/'selection.npz') as z:im=z['bgr']
        l=16+325*i;d.text((l,14),key+'   '+['上下移动','偏移选框','缓慢转动','接近边界'][i],font=font(21),fill='white')
        pic.paste(Image.fromarray(im[26:104,179:256,::-1]).resize((308,312),Image.Resampling.NEAREST),(l,57))
        for q,c in [(orig,'#ffb574'),(box,'#6ce9bc')]:
            x,y,r,b=q;d.rectangle((l+4*(x-179),57+4*(y-26),l+4*(r-179),57+4*(b-26)),outline=c,width=3)
        for q in trials:
            x,y=ast.literal_eval(q['request']);x=l+4*(x-179);y=57+4*(y-26)
            d.ellipse((x-5,y-5,x+5,y+5),fill='#fb6375' if q['status']=='INVALID' else '#62d5ff',outline='#101c29')
        n=sum(q['status']!='INVALID' for q in trials);d.text((l,380),f'接收 {n}/9   ·   选定 {box[2]-box[0]} × {box[3]-box[1]} px',font=font(18),fill='#c9dfeb')
    d.text((16,437),'真实初选图放大 4 倍。橙框：原始人工框　绿框：自动选区　蓝点：通过预检　红点：深度无效，拒绝选取。',font=font(20),fill='white')
    pic.save(OUT/'clicks.png')

if __name__=='__main__':
    cv.setNumThreads(1);rr=rows(OUT/'results.csv');frames=rows(OUT/'frames.csv');overview(rr)
    tags={'F04':('up2','上移 2 像素'),'F06':('in2','各边内缩 2 像素'),'F07':('right4','右移 4 像素'),'F11':('down4','下移 4 像素')}
    write('clips',[render(s,*tags[s['key']],rr,frames) for s in data.cohort() if s['key'] in TARGET])
