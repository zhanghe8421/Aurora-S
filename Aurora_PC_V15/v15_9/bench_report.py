from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v15_9.protocol import BUILD,HEADER,versions,verify_archive,NAMES
out=ROOT/'results/v15_9/workbench'
def load(name):
    data=json.loads((out/(name+'.json')).read_text('utf8'));assert data['build']==BUILD
    if name=='history':assert data['versions']==versions()
    else:
        assert data['fields']==len(HEADER) and data['sdk_calls']==0 and data['simulated']
        for t in data['trials']:
            p=ROOT/t['trial'];verify_archive(p,json.loads((p/'trial.json').read_text('utf8')))
    return data['trials']
hist=load('history');sim=load('sessions');ui=load('gui')
def table(items):
    text='<table><tr><th>场景 / 总帧</th><th>算法</th><th>恢复帧</th><th>确认后锁定</th><th>距离候选帧</th><th>有效搜索 / 秒</th><th>状态初筛</th></tr>'
    for item in items:
        for k,a in item['audit'].items():
            span='—' if 'active_s' not in a else format(a['active_s'],'.6f')
            vals=[item['case']+' / '+str(item['frames']),NAMES[k],','.join(map(str,a['restored_frames'])) or '—',str(a['post_lock'])+'/'+str(a['post_frames']),a['post_candidate'],span,a['screen']]
            text+='<tr>'+''.join('<td>'+str(x)+'</td>' for x in vals)+'</tr>'
    return text+'</table>'
page=f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><title>{BUILD} 复测准备</title>
<style>body{{font:16px/1.65 'Microsoft YaHei',sans-serif;max-width:1060px;margin:4% auto;padding:0 18px;color:#183449}}h1,h2{{line-height:1.3}}h2{{margin-top:34px}}th{{background:#103e54;color:white}}td,th{{padding:7px 10px;text-align:left}}table{{border-collapse:collapse;width:100%;font-size:14px}}tr:nth-child(odd){{background:#eef5f7}}p{{max-width:940px}}a{{color:#00685d}}aside{{background:#e6f7ef;padding:14px 18px;border-left:4px solid #148269}}</style>
<h1>{BUILD} ｜ 纸盒后移与相似物替换</h1>
<aside>本页为实物复测前检查，并非新一轮实物结果。三路原算法不改；V15.9L 仅延长失锁后的搜索时限至 15 秒，不控制设备。</aside>
<h2>01　历史实物录像 · {sum(t['frames'] for t in hist)} 帧回放</h2>
<p>只取上一轮 D04、D08、D09 的完整记录。原始图像、深度和选框相同；C、V15.8 逐帧关键输出与原记录一致。V15.9 和长窗口结果均为离线复算。</p>{table(hist)}
<p>D04 第 111 帧恢复，人工确认在第 249 帧，因此确认后统计只含第 250 至 333 帧。D08 长窗口搜索接近但未满 3 秒。D09 未见再次锁定，仍需新样本和画面复核。按键不能证明每帧身份。</p>
<h2>02　模拟输入 · 功能检查</h2>{table(sim)}
<p>模拟 D09 特意延迟放入替代物。另一次界面演练记录 {ui[0]['frames']} 帧；完成框选、撤销与重确认、缺列拦截、中止及断流检查。每帧 {len(HEADER)} 列，模拟阶段未调用相机。不能根据合成纹理推断实物识别率。</p>
<h2>03　独立实物验证</h2><p>按顺序做 D04 三次（原盒 30 → 40 cm），D08 一次（A 40 → B 30 cm），D09 一次（A 40 → B 40 cm）。遮挡 3 秒，确认后分别保持 6、15、15 秒。每轮重新框选。待复核试次也需保留。</p>
<p>有效搜索跨度为确认后首末搜索或候选确认帧的时间差。不计终止等待；小于 3 秒为证据不足。距离候选不是电机指令。</p>
<a href="history.json">历史回放</a> · <a href="sessions.json">模拟记录</a> · <a href="gui.json">界面自检</a> · <a href="../report.html">原开发集报告</a></html>"""
(out/'report.html').write_text(page,'utf8');print('OK',sum(x['frames'] for x in hist),sum(x['frames'] for x in sim+ui))
