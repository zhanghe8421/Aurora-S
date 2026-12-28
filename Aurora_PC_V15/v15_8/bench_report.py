"""Read-only cross check of the retained D-series self-tests; no device."""
import json,sys,csv,html
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_8.protocol import verify_archive, summarize, CASES, TAGS, NAMES, BUILD, HEADER
OUT=ROOT/'results/v15_8/bench'

def main():
    trials=[];flat=[];table=[];modes=[]
    for name in ('gui','sessions'):
        r=json.loads((OUT/(name+'.json')).read_text('utf8'))
        assert r['build']==BUILD and r['simulated'] and not r['sdk_calls'] and r['fields']==len(HEADER)
        trials+=r['trials']
    assert [x['case'] for x in trials]==list(CASES)
    for item in trials:
        p=ROOT/item['trial'];meta=json.loads((p/'trial.json').read_text('utf8'));case=meta['case'];assert p.parent.name.endswith('_V158_SIM') and meta['simulated'] and not meta['control']
        rows=verify_archive(p,meta);assert item['audit']==summarize(rows,meta)==meta['audit'] and len(rows)==item['frames'] and item['replay_pairs']==3*len(rows)
        cells=[case,CASES[case][0],len(rows)]
        for k in TAGS:
            a=meta['audit'][k];move=[r for r in rows if r['phase']=='ACTION'];count=sum(r[k+'_state']=='LOCK' for r in move)
            flat.append(dict(case=case,method=NAMES[k],frames=len(rows),action_lock=count,action_frames=len(move),**a,trial=item['trial']))
            cells.append(f"{a['post_lock']}/{a['post_frames']}")
        cells.extend([a['re_losses'],a['screen']]);table.append('<tr>'+''.join('<td>'+html.escape(str(c))+'</td>' for c in cells)+'</tr>')
        if case=='D01':
            modes=[json.loads(q.read_text('utf8')) for q in p.parent.glob('D01*/trial.json')]
            assert {x['reason'] for x in modes if x['state']=='REVIEW'}=={'STREAM_LOST','USER_ABORT'}
        if case=='D04':assert a['verify_frames']>0 and any(x['V15.8_log_error'] and x['V15.8_scale'] and x['V15.8_reason']=='restored_shift' for x in rows)
        print(case,'V15.8',count,len(move),a['post_lock'],a['post_frames'],a['re_losses'])
    with (OUT/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    n=sum(x['frames'] for x in trials);skips=sum(x['skips'] for x in trials);d10=flat[-1]
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V15.8 三算法工作台｜模拟验收</title><style>body{{margin:0;background:#eff4f6;font:16px/1.75 'Microsoft YaHei',sans-serif;color:#1a3447}}main{{margin:auto;max-width:1100px;background:white;padding:4vw}}h1,h2{{line-height:1.4}}small,strong,a{{color:#006958}}aside{{padding:16px 22px;background:#fff3dc;border-left:5px solid #db9222}}table{{width:100%;border-collapse:collapse;white-space:nowrap}}td,th{{padding:8px 10px;text-align:left;border-bottom:1px solid #deeaed}}th{{background:#153447;color:white}}tr:nth-child(even){{background:#f3f7f9}}section{{overflow:auto}}</style><main><small>AURORA S　 /　{BUILD}　 /　模拟输入　 /　未连接设备</small><h1>新工作台能否把三版结果完整地存下来？</h1><p><strong>10 个流程均完成，{n:,} 帧图像与深度、{3*n:,} 条算法输出可复现。</strong> 每次记录都回读 {len(HEADER)} 个字段。逐帧比较状态、原因、目标框、深度、D7 距离候选和再次失锁计数；不比较执行耗时。录制期间输入缓存跳过 {skips} 帧。</p><aside>通过的是记录与复核流程。模拟纹理不是实物纸盒。D03 未恢复，D02、D06 有中断；不可把流程通过解读为算法通过，更不能作为水下或机器人验收。</aside>
    <h2>01　模拟场景结果</h2><p>D01 通过隐藏的 Tk 界面测试鼠标框选、开录、撤销、确认与保存；D02–D10 通过相同采集、跟踪和存档模块驱动。每种输入一轮，D01–D09 遮挡提示 3 秒，D10 不遮挡、移动 8 秒。</p><section><table><tr><th>编号</th><th>模拟动作</th><th>总帧</th><th>V15.6-C</th><th>V15.7</th><th>V15.8</th><th>再失锁*</th><th>V15.8 初筛</th></tr>{''.join(table)}</table></section>
    <p>版本列为操作确认后锁定帧/观察帧，观察至少 6 秒，不含确认帧。* 再失锁仅列 V15.8，指首次失锁恢复后再从锁定变为非锁定的次数。D07–D09 应拒绝接管，不按锁定越多越好评价。</p><p>D10 移动阶段 V15.8 仅锁定 {d10['action_lock']}/{d10['action_frames']} 帧。即使停下来后重新锁住，也不能算连续跟踪成功。D04 记录了 VERIFY、尺度、误差和恢复帧，证明复核分支有实际日志。D03 在搜索中持续外观不匹配，最后要求重选。40→30 cm 按理想投影放大 1.33 倍，略超过 1.30 倍模板上限；可能有关，尚未单独验证因果。</p>
    <h2>02　防漏记检查</h2><ul><li>启动比对基准哈希和模型类型，错误模型或缺少 V15.8 状态列时不允许开录。</li><li>对临时副本模拟破损表头，读回失败。中止与断流各一次，均归为 REVIEW，不计入上表。</li><li>三路使用同一设备时间戳和选框，候选距离仅在有有效深度且 D7 允许时记录。所有模拟测试都禁止调用设备连接入口。</li></ul><p>使用固定随机纹理，替换物改变半数列，横移用像素近似；不代表相同包装或折射水下的实测结果。脚本触发阶段而非按身份标签控制追踪器。实物试验需另外检查相机输入率、时间间隔与延迟。</p><h2>03　下一步</h2><p>关闭旧工作台，使用 12_V15.8_实物三算法对照.cmd。先做 D01，核对保存路径以 V158_LIVE 结尾，再做 D02、D03。试验时先核实物体确实到位，再点标记和确认。</p><a href="comparison.csv">逐项统计</a>　<a href="gui.json">界面测试</a>　<a href="sessions.json">九组输入测试</a></main></html>'''
    (OUT/'report.html').write_text(page,'utf8');print(n,3*n,skips)
if __name__=='__main__':main()
