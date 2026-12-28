"""V15.5-E: synchronized, read-only depth comparison for accepted tracker frames."""
import csv
import json
import math
import shutil
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from v15_5d.stabilizer import Stabilizer

WINDOW = 90
JUMP_MM = 10.
NAMES = ('D0', 'D3', 'D7')


@dataclass(frozen=True)
class Point:
    ts: int
    values: tuple
    steps: tuple
    flags: tuple
    state: str
    reason: str


def stats(history, i):
    vals = [p.values[i] for p in history if p.values[i] is not None]
    # The first sample's predecessor is outside the window.
    steps = [p.steps[i] for p in history[1:] if p.steps[i] is not None]
    return (len(vals), float(np.std(vals)) if len(vals)>1 else None,
            max(steps, default=None), sum(v>JUMP_MM for v in steps))


def point_grid(points):
    # The tracker emits column-major samples. Render and log in image row order.
    return sorted(points, key=lambda p:(p['v'],p['u']))


class Monitor:
    def __init__(self):
        self.filters = [Stabilizer(m) for m in NAMES]
        self.window = deque(maxlen=WINDOW)
        self.context = self.last_ts = None
        self.segment = 0
        self.counts = Counter()
        self.pending = None
        self.buffer = {}
        self.burst = 0
        self.remaining = 0
        self.archive_status = ''
        self.burst_context = None
        self.file = None

    def open(self, path, source):
        self.path = Path(path)
        meta = dict(version='15.5-E', source=source, units='mm', input='tracked optical Z only; no axis fallback',
                    window=WINDOW, jump_over_mm=JUMP_MM, point_order='row major; top left to bottom right',
                    note='D7 OUTPUT is a candidate only, not a control signal. INIT/CAUTION are display only. Raw arrays optional.')
        (self.path/'comparison.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),'utf8')
        self.file = (self.path/'comparison.csv').open('w',newline='',encoding='utf-8-sig')
        self.writer = None

    def arm(self, context):
        if self.remaining: return
        if shutil.disk_usage(self.path).free < 512*1024*1024:
            raise ValueError('可用空间不足 512 MB，未启动原帧保存')
        self.burst += 1
        self.remaining = WINDOW
        self.burst_context = context
        self.archive_status = '原帧 0/90'

    def cancel(self, why):
        if self.remaining:
            self.archive_status = f'原帧中止 {WINDOW-self.remaining}/90 · {why}'
            self.remaining = 0
        self.buffer.clear()

    def remember(self, packet):
        # A bounded cache covers one in-flight worker packet plus pending SDK input.
        if self.remaining:
            ts, rgb, z, _ = packet
            if z is not None:
                self.buffer[ts] = (rgb,z)
                if len(self.buffer)>32: self.buffer.pop(next(iter(self.buffer)))

    @staticmethod
    def key(a, epoch, rev):
        return (epoch,rev,a.cfg.mode,a.m.get('user_target'),a.tid)

    def accept(self,a,epoch,rev):
        # Executed exactly once per published frame on the processing thread.
        context = self.key(a,epoch,rev)
        if context!=self.context or (self.last_ts is not None and not 0<a.ts-self.last_ts<=350_000_000):
            self.filters = [Stabilizer(m) for m in NAMES]
            self.window.clear()
            self.segment += 1
        self.context, self.last_ts = context,a.ts
        m=a.m
        locked=a.state=='LOCK' and a.box is not None and a.tid is not None
        z=m.get('z_m') if m.get('valid') and locked else None
        raw=1000.*z if z is not None and math.isfinite(z) and z>0 else None
        result=[f.update(a.ts/1e9,raw,a.box,locked,m.get('support',0),context) for f in self.filters]
        values=tuple(r.mm for r in result)
        prev=self.window[-1].values if self.window else (None,)*3
        steps=tuple(abs(b-c) if b is not None and c is not None else None for b,c in zip(values,prev))
        flags=tuple(x is not None and x>JUMP_MM for x in steps)
        r=result[-1]
        p=Point(a.ts,values,steps,flags,r.state,r.reason)
        self.window.append(p)
        a.comparison=tuple(self.window)
        self.counts['frames']+=1;self.counts[r.state]+=1
        for name,flag in zip(NAMES,flags): self.counts['jumps_'+name]+=int(flag)
        if self.remaining and self.burst_context!=context:
            self.cancel('选择或配置变化')
        if self.remaining and a.ts in self.buffer:
            n=WINDOW+1-self.remaining
            self.pending=(f'burst_{self.burst:03d}_{n:03d}.npz',self.buffer.pop(a.ts))
            self.remaining-=1
            self.archive_status=f'原帧 {n}/90'
            if not self.remaining:self.buffer.clear()

    def write(self,a):
        p=a.comparison[-1];m=a.m
        name=''
        if self.pending:
            name,(rgb,z)=self.pending;self.pending=None
            try:
                np.savez(self.path/name,ts_ns=np.int64(a.ts),rgb=rgb,z_m=z)
                self.counts['raw_files']+=1
            except OSError as err:
                name='';self.remaining=0;self.archive_status='原帧保存失败，请检查磁盘'
                self.counts['archive_errors']+=1
                print('archive error:',err)
        row=dict(ts_ns=a.ts,segment=self.segment,mode=a.cfg.mode,tid=a.tid,user_target=m.get('user_target'),
                 state=a.state,zone=a.zone,box=json.dumps(a.box),support=m.get('support'),raw_file=name,
                 D7_state=p.state,D7_reason=p.reason,D7_candidate_mm=p.values[2] if p.state=='OUTPUT' else None)
        for i,label in enumerate(NAMES):
            row[label+'_mm']=p.values[i];row[label+'_step_mm']=p.steps[i];row[label+'_jump']=int(p.flags[i])
        pts=point_grid(m.get('points',[]))
        for k in range(9):
            pt=pts[k] if k<len(pts) else {}
            row[f'p{k+1}_mm']=pt['z']*1000 if pt.get('z') is not None else None
            row[f'p{k+1}_status']=pt.get('status')
        if self.writer is None:
            self.writer=csv.DictWriter(self.file,fieldnames=list(row));self.writer.writeheader()
        self.writer.writerow(row)
        if self.counts['frames']%15==1 or name:self.file.flush()

    def close(self):
        self.cancel('会话结束')
        if self.file:self.file.close()
        (self.path/'comparison_summary.json').write_text(json.dumps(dict(counts=dict(self.counts),
            segments=self.segment,archive_status=self.archive_status),indent=2,ensure_ascii=False),'utf8')
