from pathlib import Path
import numpy as np,json,csv,geometry,cv2
from PIL import Image, ImageDraw,ImageFont
root=Path(__file__).resolve().parent/'runs'; paths=[root/'20261221_090522_840889_TARGET_LIVE',root/'20261221_090646_034500_TARGET_LIVE'];out=root/'20261221_0905_results';out.mkdir(exist_ok=True);rows=[];text=['Aurora S  |  2026-12-21  近距离物体双点复核','', '测量对象：校正图固定像素。A 为白十字最近像素 (219,78)，B 为上移 20 像素 (219,58)。','首轮查看深度分布后选 B，第二轮不再移动测点。相机及目标是否移动、物体具体轮廓、尺量距离与起算面尚未确认。','每轮 3 组 × 30 个不同的同戳配对帧，组间间隔约 1.5 秒。各点分别调用原版 geometry.measure，5×5 邻域中位值；无效点不补值。','Z 为沿校正相机光轴的深度，R 为到测点的空间斜距，标准差为有效 Z 样本标准差。标准差不等于绝对误差。'];im=Image.new('RGB',(1460,920),'#f2f6fa');g=ImageDraw.Draw(im)
def label(x,y,s,n=24,col='#152e45',bold=False,anchor='la'):
 f=ImageFont.truetype('C:/Windows/Fonts/'+('msyhbd.ttc' if bold else 'msyh.ttc'),n);g.text((x,y),s,font=f,fill=col,anchor=anchor)
label(52,30,'Aurora S   /   白十字附近的深度可用性',40,bold=True);label(54,98,'2026-12-21   ·   每轮 90 帧   |   局部视场：u = 170–269，v = 20–119   |   颜色表示有正深度值的帧占比',24)
seen=set()
for i,p in enumerate(paths):
 d=np.load(p/'depth_only.npz');z=d['z'];ts=d['ts_ns'];s=json.loads((p/'session.json').read_text('utf8'));c=s['calibration'];assert z.shape==(90,224,416) and np.all(np.diff(ts)>0) and s['all_samples_paired'] and seen.isdisjoint(ts);seen.update(ts);text+=['',s['start']+'   '+p.name];x=50+705*i;y=210;label(x,150,['首轮  09:05:22   /   探索','复测  09:06:46   /   固定双点'][i],30,bold=True)
 freq=((z>0)&np.isfinite(z)).mean(0)[20:120,170:270];lut=np.array([[29,42,63],[40,102,147],[54,163,162],[180,232,205],[253,233,130]]);rgb=np.stack([np.interp(freq,np.linspace(0,1,5),ch) for ch in lut.T],axis=-1);im.paste(Image.fromarray(rgb.astype('uint8')).resize((500,500),Image.Resampling.NEAREST),(x,y))
 for key,v in [('A',78),('B',58)]:
  rr=[]
  for j,a in enumerate(z):
   m=geometry.measure(a,c,(219,v));row=dict(run=i+1,group=j//30+1,frame=j%30+1,ts_ns=int(ts[j]),point=key,**m);rows.append(row);rr.append(row)
  text.append(f'{key} (219,{v})');
  for k in [1,2,3,0]:
   chunk=[a for a in rr if not k or a['group']==k];good=[a for a in chunk if a['valid']];zs=[a['z_m']*100 for a in good];rs=[a['range_m']*100 for a in good];h=(f'第{k}组' if k else '合计')+f'   通过 {len(zs)}/{len(chunk)}';
   if zs:h+=f'   Z中位 {np.median(zs):.2f} cm   Z均值 {np.mean(zs):.2f} cm   R中位 {np.median(rs):.2f} cm';
   if len(zs)>1:h+=f'   Z标准差 {np.std(zs,ddof=1)*10:.2f} mm'
   text.append(h)
  cx=x+247;cy=y+(v-20)*5+2
  for co,w in [('#101726',7),('#ffffff',3)]:g.ellipse((cx-12,cy-12,cx+12,cy+12),outline=co,width=w);g.line((cx+12,cy,x+507,cy),fill=co,width=w)
  label(x+515,cy-36,key+'  '+str(len(zs))+'/90',24,bold=True);label(x+515,cy+4,f'{np.median(zs):.2f} cm',22)
for j in range(501):g.line((50+j,741,50+j,757),fill=tuple(int(np.interp(j/500,np.linspace(0,1,5),ch)) for ch in lut.T))
label(50,763,'0%',20);label(550,763,'100%',20,anchor='ra');label(610,732,'A：白十字处       B：上方 20 像素',25,bold=True)
label(50,814,'点旁标注为通过邻域检查的帧数及 Z 中位数。底图只统计正且有限的深度值，不代表精度。',24);label(50,856,'B 点读数更连续，但尚未用尺量距离核验。图中不含相机照片。',24)
im.save(out/'depth_check.png');assert len(seen)==180 and len(rows)==360
with (out/'two_points.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
a=json.loads((root/'20261221_090557_950376_STEREO_LIVE'/'diagnostic.json').read_text('utf8'));text+=['','独立视差诊断  20261221_090557_950376_STEREO_LIVE',f"另取 {len(a['checks'])} 对双目图，筛选后全画面 {a['compared']} 个可比点次，{a['within_1px']} 个差异不超过 1 像素，绝对视差差中位数 {a['median_abs_disparity_difference_px']:.3f} 像素。并非目标点专属标定或准确率。",'','结论：本次白十字位于深度缺失区附近，B 点的可用性在复测中保持。不能将上移 20 像素设为通用修复规则。目标身份、真实尺寸和距离尚未核实，不报告绝对误差。','数据：two_points.csv 每帧两点。两轮原始深度数组和时间戳在对应目录 depth_only.npz。未保存彩色视频。'];(out/'实物测距复核.txt').write_text('\n'.join(text),encoding='utf-8-sig');print('\n'.join(text));print(im.size)
