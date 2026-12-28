"""Render recorded decisions only; annotations are never tracker inputs."""
from tank_eval import scale_scene
from evaluate import load,engine,HERE
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import cv2 as cv, numpy as np,csv,ast
out=HERE/'results'
@lru_cache(None)
def font(size):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
def read(file):
    with (out/file).open(encoding='utf-8-sig') as h:yield from csv.DictReader(h)
navy='#101E2B';white='#F0F5F8';yellow='#FFDA52';green='#34FF97';red='#FF5656';gray='#AFC1CE'
colors={'ok':green,'wrong':red,'unmatched':'#FFAC45','pause':gray}
labels={'ok':'正确','wrong':'误锁邻鱼','unmatched':'未匹配','pause':'暂停'}
video=out/'comparison.mp4'
def panel(im,gt,pair,title,desc,frame,tank=False):
    img=Image.new('RGB',(1280,586),navy);d=ImageDraw.Draw(img)
    def txt(x,y,t,c=white,size=22):d.text((x,y),t,font=font(size),fill=c)
    txt(13,10,title,white,26);txt(1060,12,'原片帧号  '+str(frame) if not tank else '仿真帧号  '+str(frame),gray,20)
    raw=Image.fromarray(cv.cvtColor(im,cv.COLOR_GRAY2RGB if im.ndim==2 else cv.COLOR_BGR2RGB)).resize((624,336))
    for j,(b,tag,num) in enumerate(pair):
        x=12+632*j;y=103
        img.paste(raw,(x,y));txt(x,61,('V1.3-D   基准' if j==0 else ('V1.4   多尺度追踪' if tank else 'V1.4   跨号试验开启')))
        txt(x+389,61,labels[tag]+('   ID '+num if num else ''),colors[tag])
        def box(p,r):return (x+1.5*p[0]-r,y+1.5*p[1]-r,x+1.5*p[2]+r,y+1.5*p[3]+r)
        if gt is not None:
            a,k,u,v=map(round,box(gt,5))
            for i in range(a,u,10):
                for h in (k,v):d.line((i,h,min(i+6,u),h),yellow,3)
            for i in range(k,v,10):
                for h in (a,u):d.line((h,i,h,min(i+6,v)),yellow,3)
        if b is not None:d.rectangle(box(b,0),outline=colors[tag],width=3)
    txt(13,458,'黄虚线：标注目标（外扩显示）',yellow,20);txt(355,458,'绿框：正确',green,20);txt(495,458,'红框：误锁',red,20);txt(654,458,'橙框：未匹配','#FFAC45',20);txt(847,458,'没有输出框：暂停',gray,20)
    txt(13,504,desc,white,23);txt(13,550,'PC 离线逐帧复盘    /    416 × 224 输入    /    0.5 倍速    /    不含真实深度或云台反馈',gray,17)
    writer.write(cv.cvtColor(np.asarray(img),cv.COLOR_RGB2BGR))

def render():
    logs={(r['version'],int(r['frame'])):r for r in read('tank_audit.csv') if r['scene']=='decoy'}
    for i,(im,box,hidden) in enumerate(scale_scene(8,True)):
        if not i:continue
        pair=[]
        for v in ['V13D','V14']:
            r=logs[v,i];assert tuple(ast.literal_eval(r['truth']))==box
            pair.append((ast.literal_eval(r['output']) if r['output'] else None,'ok' if r['status']=='correct' else 'wrong' if r['output'] else 'pause',''))
        desc='目标大小随时间变化。观察左右两侧何时停止输出追踪框。' if i<78 else '原目标已遮挡。画面中右侧出现的是同款干扰标牌，不应跟随。' if hidden else '左侧原目标重现。新版连续确认两帧后恢复，没有转向右侧干扰标牌。'
        panel(im,None if hidden else box,pair,'01   水族箱实拍背景 + 合成标牌   /   尺度变化与同款干扰',desc,i,True)
    for seq,target,title,desc in [('SN-013',5,'02   鱼群录像   /   SN-013   /   跨号恢复成功','标注目标为第 5 号鱼。轨迹编号从 6 变为 16 后，新版重新跟上原鱼。'),('MSK-002',32,'03   鱼群录像   /   MSK-002   /   跨号恢复失败','目标是 32 号鱼。轨迹 9 已误跟 36 号鱼；新版改接轨迹 57 后仍跟错，跨号默认关闭。')]:
        key,first=next((k,start+200) for k,(code,start) in engine.SEQUENCES.items() if seq==code)
        frames,rows,gt,_=load(HERE/'cache'/f'{seq}_{first}_next_color.npz')
        logs={(r['mode'],int(r['frame_offset'])):r for r in read('next_color/audit.csv') if r['seq']==seq and int(r['gt_target'])==target and r['start_offset']=='0'}
        for i in range(1,101):
            im=cv.resize(engine.fish_frame(key,i+200),(416,224),interpolation=cv.INTER_AREA)
            assert np.array_equal(cv.cvtColor(im,cv.COLOR_BGR2GRAY),frames[i]);pair=[]
            for mode in ['baseline','full']:
                r=logs[mode,i];n=r['output_id'];b=next(row[:4] for row in rows[i] if str(row[4])==n) if n else None
                pair.append((b,r['verdict'],n))
            panel(im,gt[i][target],pair,title,desc,first+i)
if __name__=='__main__':
    writer=cv.VideoWriter(str(video),cv.VideoWriter_fourcc(*'mp4v'),12.5,(1280,586));assert writer.isOpened()
    try:render()
    finally:writer.release()
    cap=cv.VideoCapture(str(video));i=0;thumb=[]
    while True:
        ok,im=cap.read()
        if not ok:break
        i+=1
        if i in (114,238,337):thumb.append(cv.resize(im,(768,352)))
    cap.release();assert i==379,i
    cv.imencode('.jpg',np.vstack(thumb))[1].tofile(str(out/'preview.jpg'));print('decoded frames',i)
