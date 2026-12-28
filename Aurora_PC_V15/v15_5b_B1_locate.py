from v15_5b_A3_capture import *
d=sorted((ROOT/'results'/'v15_5').glob('*_probe'))[-1]
c=json.loads((d/'session.json').read_text('utf8'))['calibration']
a=cv.imdecode(np.fromfile(BASE/'20261223_101015_399599_A3_40cm'/'first.png',np.uint8),0)[48:76,203:227]
for i in (1,45,90):
 z=np.load(d/f'depth_{i}.npy');g=cv.imdecode(np.fromfile(d/f'frame_{i}.png',np.uint8),0)
 k,l,r,cen=cv.connectedComponentsWithStats(((z>.24)&(z<.50)).astype('uint8'))
 for idx in np.argsort(-r[1:,4])[:7]+1:print(i,r[idx],round(np.median(z[l==idx]),4))
 for w in [20,24,28,32,36]:
  t=cv.resize(a,(w,round(w*28/24)));_,val,_,(x,y)=cv.minMaxLoc(cv.matchTemplate(g,t,cv.TM_CCOEFF_NORMED));print(w,x,y,round(val,3),depth_roi(z,c,(x,y,x+w,y+len(t))).get('z_m'))
 if len(sys.argv)>1:
  box=tuple(map(int,sys.argv[1].split(',')));x,y,u,v=box;p=g[y:v,x:u];print(i,box,p.std(),np.shape(cv.goodFeaturesToTrack(p,60,.02,3)),depth_roi(z,c,box))
