from v15_5b_A3_review import BASE,load,csv,np,sys,Image,ImageDraw,ImageFont,json
from fusion import Guard

def run(name):
    root=BASE/name
    cv=Image.new('RGB',(1360,764),'#f4f8fb');d=ImageDraw.Draw(cv)
    def tx(x,y,s,size=22,b=False,c='#143747'):
        font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',size)
        assert x+d.textlength(s,font=font)<1360,s
        d.text((x,y),s,font=font,fill=c,anchor='lt')
    tx(40,29,'同一套双警戒框，为什么静止时也会出现弱跟随？',34,True)
    tx(40,92,'两组实机校正画面均取第 2 帧。绿框：选区  /  白点：选区中心  /  青线：内警戒框  /  橙线：外警戒框',21)
    for i,(f,label) in enumerate([(BASE/'20261223_085848_195033_A2_30cm','30 厘米'),(root,'40 厘米')]):
        s=load(f/'audit.json');m=load(f/'protocol.json');x=40+i*656
        with (f/'frames.csv').open(encoding='utf-8-sig') as file:r=list(csv.DictReader(file))[1]
        a,b,u,v=json.loads(r['box']);cx=(a+u)/2;cy=(b+v)/2
        cfg=m['config'];assert cfg['inner']==44 and cfg['outer']==82 and Guard().update([a,b,u,v],416,224,44,82)==r['zone']
        tx(x,151,label+'   /   '+r['zone']+('  中心稳定' if not i else '  弱跟随'),26,True)
        arr=np.memmap(f/'rgb.u8',mode='r',dtype=np.uint8,shape=(s['n']+1,*m['rgb_shape']))
        cv.paste(Image.fromarray(arr[1]).resize((624,336),Image.Resampling.NEAREST),(x,201))
        def pt(q,t):return x+round(1.5*q),201+round(1.5*t)
        for k,col in [(.44,'#35eaff'),(.82,'#ffb12f')]:
            d.rectangle((pt(208*(1-k),112*(1-k)),pt(208*(1+k),112*(1+k))),outline=col,width=2)
        d.rectangle((pt(a,b),pt(u,v)),outline='#67fd5d',width=3);xx,yy=pt(cx,cy);d.ellipse((xx-4,yy-4,xx+4,yy+4),fill='white',outline='black')
        tx(x,565,f'中心纵坐标 {cy:.0f} 像素，内框上沿 62.72 像素',22,True)
        tx(x,613,f'中心在内框上沿{"下" if cy>62.72 else "上"}方 {abs(cy-62.72):.2f} 像素，偏离比例 {100*abs(cy-112)/112:.2f}%。',21)
    tx(40,691,'判断依据是选区在画面中的位置，不是物体与相机的距离。此处仅显示软件判定，未驱动云台。',22,True)
    cv.save(root/'guard_compare.png')
if __name__=='__main__':run(sys.argv[1])
