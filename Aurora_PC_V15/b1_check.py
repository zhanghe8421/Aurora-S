from v15_5b_B1_capture import *
d=sorted(BASE.glob('*_B1_lateral'))[-1];c=json.loads((d/'protocol.json').read_text('utf8'))['calibration'];rows=list(csv.DictReader((d/'frames.csv').open(encoding='utf-8-sig')));n=min(len(rows),(d/'z.f32').stat().st_size//(224*416*4),(d/'rgb.u8').stat().st_size//(224*416*3));im=np.memmap(d/'rgb.u8',np.uint8,'r',shape=(n,224,416,3));z=np.memmap(d/'z.f32',np.float32,'r',shape=(n,224,416));g=lambda i:cv.cvtColor(im[i],cv.COLOR_BGR2GRAY);t=g(0)[40:77,201:233]
def locate(i):
 a=g(i);s,x,y,w=max((v[1],*v[3],w) for w in [24,28,32,36,40,44] for v in [cv.minMaxLoc(cv.matchTemplate(a,cv.resize(t,(w,round(w*37/32))),cv.TM_CCOEFF_NORMED))]);b=(x,y,x+w,y+round(w*37/32));return s,b,depth_roi(z[i],c,b).get('z_m')
if __name__=='__main__':
 for i in [0,123,124,125,*range(135,n,70),n-1]:print(i+1,round(float(rows[i]['sec']),2),locate(i),rows[i]['fixed'])
