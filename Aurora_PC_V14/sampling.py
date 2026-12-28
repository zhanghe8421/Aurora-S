"""Take a fixed number of processed timestamps, not a quota of valid points."""
import numpy as np
from collections import Counter
from datetime import datetime
import json, math

class Trial:
    def __init__(self,path):
        self.path=path;self.active=False;self.status='';self.last_report=None
    def begin(self,txt,frame):
        if self.active:raise ValueError('已有采样正在进行')
        self.axis=bool(frame and frame.tid is None and getattr(frame,'m',{}).get('axis'))
        if not self.axis and (not frame or frame.state!='LOCK'):raise ValueError('请先锁定目标，或取消选择后改用光轴定点')
        try:ref=float(txt.strip()) if txt.strip() else None
        except ValueError:raise ValueError('请输入以米为单位的正数，或留空') from None
        if ref is not None and not (math.isfinite(ref) and ref>0):raise ValueError('真值须为正数')
        self.ref=ref;self.rows=[];self.ts=frame.ts;self.tid=frame.tid;self.cfg=frame.cfg
        if self.axis:
            self.fixed=(frame.m['axis']['u'],frame.m['axis']['v'])
        else:
            x,y,r,b=frame.box
            self.fixed=(round((x+r)/2),round((y+b)/2))
        self.active=True;self.status='采样 0/90';self.last_report=None
    def push(self,a,depth=None,cal=None):
        if not self.active or a.ts<=self.ts:return
        if a.tid!=self.tid or a.cfg!=self.cfg or a.ts-self.ts>800_000_000:
            self.finish('选择、配置或数据流变化');return
        self.ts=a.ts
        fixed={}
        if depth is not None:
            from fusion import geometry
            fixed=geometry.measure(depth,cal,self.fixed)
        m=fixed if self.axis else a.m
        self.rows.append(dict(fixed_z_m=fixed.get('z_m'),ts_ns=a.ts,state=a.state,box=a.box,reason=m.get('reason',''),
              z_m=m.get('z_m') if m.get('valid') else None,u=m.get('u'),v=m.get('v')))
        self.status=f'采样 {len(self.rows)}/90'
        if len(self.rows)==90:self.finish('')
    def finish(self,reason):
        if not self.active:return
        self.active=False
        z=np.array([r['z_m'] for r in self.rows if r['z_m'] is not None]);n=len(z)
        report=dict(source="axis" if self.axis else "tracker",aborted=reason,reference_z_m=self.ref,selected=self.tid,config=vars(self.cfg),
            frames=len(self.rows),valid=n,states=dict(Counter(r['state'] for r in self.rows)),rows=self.rows)
        fixed=np.array([r['fixed_z_m'] for r in self.rows if r['fixed_z_m'] is not None])
        report.update(fixed_uv=self.fixed,fixed_valid=len(fixed))
        if len(fixed):report.update(fixed_median_m=float(np.median(fixed)),fixed_std_mm=float(fixed.std()*1000))
        msg=('光轴 ' if self.axis else '跟踪 ')+f'有效 {n}/{len(self.rows)}'
        if n:
            report.update(median_m=float(np.median(z)),std_mm=float(z.std()*1000))
            msg+=f"  Z {report['median_m']:.3f} m  σ {report['std_mm']:.2f} mm"
        if n and self.ref is not None and not reason:
            e=1000*(z-self.ref)
            report.update(bias_mm=float(e.mean()),mae_mm=float(abs(e).mean()),rmse_mm=float(np.sqrt((e**2).mean())),p95_abs_mm=float(np.percentile(abs(e),95)))
            msg+=f"  MAE {report['mae_mm']:.1f} mm"
        elif self.ref is None:msg+='  无真值'
        if reason:msg='中止：'+reason
        self.status=msg;self.last_report=report
        stem=self.path/datetime.now().strftime('sample_%H%M%S_%f')
        stem.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        lines=['Aurora S | 静态光轴深度 Z • PC 采样',msg,'单位：米；按处理帧统计，无效帧不参与误差。',f'人工输入 Z 基准：{self.ref if self.ref is not None else "未提供"}',f'状态：{report["states"]}']
        if len(fixed):lines.append(f"固定像素 {self.fixed}：{len(fixed)}/{len(self.rows)}，Z 中位 {report['fixed_median_m']:.4f} m，σ {report['fixed_std_mm']:.2f} mm（非目标身份依据）")
        if not self.axis and any(r['state']!='LOCK' for r in self.rows):lines.append('注意：期间发生失锁或重确认，不建议用作标定。')
        for key,label in [('bias_mm','平均偏差'),('mae_mm','平均绝对误差'),('rmse_mm','均方根误差'),('p95_abs_mm','绝对误差 P95')]:
            if key in report:lines.append(f'{label}：{report[key]:.2f} mm')
        lines.append('仅用于静止平面；若目标移动、换物或基准非校正相机光心，请作废该组。')
        stem.with_suffix('.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
