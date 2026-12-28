from v15_5b_A2_capture import *
d=ROOT/'results'/'v15_5'/'20261223_100856_098361_probe'
c=json.loads((d/'session.json').read_text('utf8'))['calibration']
a=cv.imdecode(np.fromfile(BASE/'20261223_085848_195033_A2_30cm'/'first.png',np.uint8),0)[54:78,208:244]
for i in (1,45,90):
 z=np.load(d/f'depth_{i}.npy');g=cv.imdecode(np.fromfile(d/f'frame_{i}.png',np.uint8),0)
 k,l,r,cen=cv.connectedComponentsWithStats(((z>.32)&(z<.48)).astype('uint8'))
 for idx in np.argsort(-r[1:,4])[:8]+1:
    x,y,w,h,v=map(int,r[idx]);print(i,r[idx],round(np.median(z[l==idx]),4))
 if i==45:
    print('template similarity');
    for w in range(20,37,2):
      t=cv.resize(a,(w,round(w*2/3)),interpolation=cv.INTER_AREA);_,val,_,(x,y)=cv.minMaxLoc(cv.matchTemplate(g,t,cv.TM_CCOEFF_NORMED));print(w,x,y,val,depth_roi(z,c,(x,y,x+w,y+len(t))).get('z_m'))
 for box in [tuple(map(int,sys.argv[1].split(',')))] if len(sys.argv)>1 else []:
    x,y,u,v=box;p=g[y:v,x:u];print(i,box,p.std(),len(cv.goodFeaturesToTrack(p,60,.02,3)),depth_roi(z,c,box))
