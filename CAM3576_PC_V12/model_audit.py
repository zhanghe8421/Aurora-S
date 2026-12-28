from pathlib import Path as P
import sys,json,hashlib,collections,os
from collections import Counter
V=P(__file__).resolve().parent
sys.path.insert(0,str(V));from student import SOURCE as U,StudentV6
sys.path.insert(0,str(U));import make_teacher as mt
import torch,numpy as np,ultralytics
from ultralytics import YOLO
D=P('sim/data/external'); out={}
paths=mt.gather(); origins={mt.stem_of(f):['LSUI','TUB','ROV'][next(i for i,base in enumerate(mt.SRC_DIRS) if f.startswith(base))] for f in paths};print('total',Counter(origins.values()))
def manifest(k):return [json.loads(l)['raw'] for l in (U/'data'/k/'manifest.jsonl').read_text().splitlines()]
items=manifest('pairs_low');assert set(items)==set(manifest('pairs_mid'))==set(manifest('pairs'))
out['enhance_data']={k:Counter(origins.get(P(x).stem[:-4],'unknown') for x in items if x.startswith(k+'/')) for k in ['train','val']};print(out)
for k in ['brackishmot','mft25']:
 for split in ['train','val']:
  p=D/(k+'_yolo_single')/'labels'/(split+'.cache')
  if not p.is_file():continue
  data=np.load(p,allow_pickle=True).item();rows=data['labels'];cls=Counter(int(c) for r in rows for c in r['cls'].reshape(-1));seq=Counter(P(r['im_file']).name.split('__' if k=='mft25' else '_')[0] for r in rows);res=dict(frames=len(rows),boxes=sum(cls.values()),classes=cls,seq=seq,empty=sum(len(r['cls'])==0 for r in rows));out[k+'_'+split]=res;print(k,split,res)
pt=P('sim/weights/mft25_3ep_best.pt');best=P('sim/runs/mft25/mft25_yolov8n_640_3ep/weights/best.pt');a=U/'runs/udcp_v6/last.pth';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();out['hashes']={p.name:sha(p) for p in [pt,best,a]};print(out['hashes']);print('version',ultralytics.__version__)
net=StudentV6();m=YOLO(str(pt));print(m.names,net.iteration);print('metrics',str(m.ckpt.get('train_metrics'))[:300]);print('model',m.ckpt['train_args']['model']);print('base',YOLO('models/yolov8n.pt').ckpt.get('train_args',{}).get('data'))
out['ultralytics']=ultralytics.__version__;out['iter']=net.iteration
count=lambda m:sum(p.numel() for p in m.parameters());shape=lambda a:list(a.shape) if hasattr(a,'shape') else [shape(t) for t in a] if isinstance(a,(list,tuple)) else str(type(a))
for key,model in [('student',net.model),('yolo',m.model)]:
 ops=Counter(type(l).__name__ for l in model.modules() if not list(l.children()));layers=[];print(key,count(model),ops);dct=out[key]=dict(params=count(model),ops=ops,layers=layers);hooks=[]
 for name,mod in (model.named_children() if key=='student' else model.model.named_children()):
  hooks.append(mod.register_forward_hook(lambda mod,x,y,n=name: layers.append(dict(index=n,op=mod.__class__.__name__,src=getattr(mod,'f',''),params=count(mod),output=shape(y)))))
 sizes=[(272,480)] if key=='student' else [(384,640),(640,640)]
 for h,w in sizes:
  if len(layers):
   for hook in hooks:hook.remove()
  cv=[]
  def cost(l,x,y):cv.append(y.numel()*(l.weight[0].numel()))
  ch=[l.register_forward_hook(cost) for l in model.modules() if isinstance(l,(torch.nn.Conv2d,torch.nn.Linear))];model.eval()
  with torch.inference_mode():r=model(torch.zeros((1,3,h,w),device=next(model.parameters()).device))
  dct[str(h)+'x'+str(w)+'_macs']=sum(cv);print('MAC',sum(cv),shape(r));
  for hook in ch:hook.remove()
 for hook in hooks:hook.remove()
 print([(x['op'],x['params']) for x in layers]);assert sum(x['params'] for x in layers)==count(model)
print('dfl',m.model.model[-1].reg_max)
seen=[];hook=m.model.model[0].register_forward_pre_hook(lambda mod,x:seen.append(shape(x[0])));m.predict(np.zeros((1080,1920,3),dtype=np.uint8),imgsz=640,conf=.1,verbose=False);hook.remove();print('actual yolo',seen);out['detector_inputs']=seen
(V/'tests/model_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
