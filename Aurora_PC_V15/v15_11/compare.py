"""Display the selected seed and replay the exact same D04-2 sensor pairs."""
from pathlib import Path
import sys,ast,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_11.evaluate import BASE,NEW,records,ROOT,OUT,cv,np,Foreground,inputs,sample
from v15_9 import video
from PIL import Image,ImageDraw


def seed_picture(s,box,selected):
    sel,ts,im,d=sample(s);_,g,z,_=sel;obj=Foreground();obj.select(*sel[:3],box);assert obj.roi==selected
    center=np.array([(box[0]+box[2])//2,(box[1]+box[3])//2]);x,y=center-[52,44]
    raw=cv.cvtColor(g,cv.COLOR_GRAY2RGB);m=obj.selection['plane_m'];band=max(.035,.10*m)
    mask=((abs(z-m)<=band)&(z>=obj.opt.min_z)&(z<=obj.opt.max_z)).astype('u1');_,ids=cv.connectedComponents(mask)
    cx,cy=obj.selection['centroid'];fg=ids==ids[cy,cx];tint=raw.copy();tint[fg]=(raw[fg]*.55+np.array([30,221,183])*.45).astype('uint8')
    pic=Image.new('RGB',(1312,506),'#0b1c2c');draw=ImageDraw.Draw(pic)
    for j,(title,src,border,colour) in enumerate([('① 手动框右移 2 像素',raw,box,'#ffc36b'),('② 中心深度连通区域',tint,box,'#ffc36b'),('③ 修正后的追踪框',raw,selected,'#52ebbc')]):
        left=16+j*432;draw.text((left,15),title,fill=colour,font=video.font(22));crop=Image.fromarray(src[y:y+88,x:x+104]).resize((416,352),Image.Resampling.NEAREST);pic.paste(crop,(left,66))
        def rect(b,col,width):
            a,c,r,v=b;draw.rectangle((left+4*(a-x),66+4*(c-y),left+4*(r-x)-1,66+4*(v-y)-1),outline=col,width=width)
        rect(border,colour,3)
        if j==2:
            for u,v,k in obj.panels[1.]:
                l=selected[0]+u;t=selected[1]+v;rect((l,t,l+len(k),t+len(k)),'#79bfff',2)
        desc=[f'人工框 {box[2]-box[0]} × {box[3]-box[1]} 像素',f'同深度前景占比 {obj.selection["coverage"]:.1%}',f'前景占比 {obj.selection["fill"]:.1%} · 蓝框为复核区'][j]
        draw.text((left,438),desc,font=video.font(19),fill='white')
    pic.save(OUT/'selection.png')


def main():
    scene=next(s for s in inputs() if s['key']=='D04-2');p=ROOT/scene['path']
    m,original,images,t,marks=video.load(p);data=[a for a in records.rows(OUT/'decisions.csv') if a['key']=='D04-2' and a['variant']=='R']
    picks=[a for a in records.rows(OUT/'trials.csv') if a['key']=='D04-2' and a['variant']=='R' and a['offset']=='2']
    entry=next(q for q in picks if q['method']==NEW);seed_picture(scene,ast.literal_eval(entry['requested']),ast.literal_eval(entry['selected']))
    m.update(build='PC 离线复算',case='D04-2',scenario='初始选框右移 2 像素',state='同源对照',algorithms={BASE:BASE,NEW:NEW})
    video.COLORS.update({BASE:'#ffc36b',NEW:'#52ebbc'})
    rows=[dict(frame=r['frame'],phase=r['phase']) for r in original]
    for k in (BASE,NEW):
        echo=[x for x in data if x['method']==k];assert len(echo)==len(rows);was=False;lost=False;breaks=0
        for i,(r,item) in enumerate(zip(rows,echo)):
            assert int(item['frame'])==i+1
            if item['state']!='LOCK':
                breaks+=int(was and lost);lost=True
            was=item['state']=='LOCK'
            r[k+'_re_losses']=breaks;r[k+'_z_m']=item['depth']
            for attr in ('state','reason','box'):r[k+'_'+attr]=item[attr]
    hit=int(entry['first']);marks[hit]='V15.11 恢复';vis=video.Overlay(m,images.shape[1:],len(rows),marks)
    def render(i,im):return vis.draw(im,rows[i],t[i])
    fps=round((len(t)-1)/t[-1],3)
    info=video.encode(OUT/'D04-2_R2.mp4',(1280,720),fps,images,render)
    slow=video.encode(OUT/'D04-2_R2_slow.mp4',(1280,720),round(fps/4,3),images[94:147],lambda i,im:render(i+94,im))
    assert cv.imwrite(str(OUT/'recovery.jpg'),render(hit-1,images[hit-1]),[cv.IMWRITE_JPEG_QUALITY,96]);print(info,slow)
if __name__=='__main__':main()
