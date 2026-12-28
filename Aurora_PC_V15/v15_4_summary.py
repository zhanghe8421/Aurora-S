"""Descriptive telemetry only. Neither a LOCK nor a valid depth is identity truth."""
from collections import Counter
from pathlib import Path
import csv,json


def ratio(a,b):
    return f'{a}/{b}（{100*a/b:.1f}%）' if b else '无样本'


def summarize(source):
    source=Path(source)
    states=Counter();reasons=Counter();zones=Counter();valid=0
    with (source/'frames.csv').open(encoding='utf-8-sig',newline='') as fp:
        for row in csv.DictReader(fp):
            if row['mode']!='roi':continue
            state=row['state'];states[state]+=1
            if state!='LOCK':continue
            zones[row['zone']]+=1
            if row['valid']=='1':valid+=1
            else:reasons[row['reason'] or '原因未记载']+=1
    locked=states['LOCK'];attempted=locked+states['SEARCH']+states['CONFIRM']
    meta=json.loads((source/'session.json').read_text('utf-8-sig'))
    lines=['普通物体追踪记录 | '+source.name,'数据源：'+str(meta.get('device') or '未确认'),
           '会话错误：'+str(meta.get('error') or '未记录错误'),
           f"框选模式 {sum(states.values())} 帧；未选择 {states['IDLE']} 帧；等待重选 {states['RESELECT']} 帧。",
           f"搜索 {states['SEARCH']} 帧；恢复确认 {states['CONFIRM']} 帧。",
           '尝试追踪时有框：'+ratio(locked,attempted)+'，分母只含锁定、搜索和确认。',
           '锁定帧测距有效：'+ratio(valid,locked)+'，不等于距离准确。',
           '锁定帧分区：'+('；'.join(f'{k} {v} 帧' for k,v in zones.items()) or '无'),
           '锁定时无效原因：'+('；'.join(f'{k} {v} 帧' for k,v in reasons.most_common()) or '无记录'),
           '仅统计已处理并写入日志的帧，未含丢帧。连续未重选会增加等待帧。',
           '无身份真值，不能由锁定率推断跟对了目标。标准距离误差另见有真值的 sample 记录。']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    # Historical log: write a sidecar under the new experiment, never in the old run.
    here=Path(__file__).resolve().parent
    source=here.parent/'Aurora_PC_V13D/runs/20261221_102912_210159_LIVE'
    text=summarize(source);print(text)
    (here/'results/v15_4/previous_v13d.txt').write_text(text,encoding='utf-8-sig')
