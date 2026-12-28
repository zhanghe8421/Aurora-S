"""Prepare the local review page and verify all linked artifacts."""
from pathlib import Path
import os,sys,html,re,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_12.protocol import ROOT,BUILD,HEADER,TAGS,NEW,CASES,versions,verify_archive
from v15_12.videos import read,cv,np
OUT=ROOT/'results/v15_12'

def load(name):
    d=read(OUT/(name+'.json'));assert d['versions']==versions() and d['build']==BUILD
    return d

def link(p,text):
    href=Path(os.path.relpath(p,OUT)).as_posix();return f'<a href="{href}">{html.escape(text)}</a>'

def table(header,items):
    return '<div><table><tr>'+''.join('<th>'+v+'</th>' for v in header)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in items)+'</table></div>'

def main():
    d=load('sessions');gui=load('gui');hist=load('history');scales=load('scales')
    assert d['fields']==gui['fields']==len(HEADER) and d['sdk_calls']==gui['sdk_calls']==0
    assert [t['case'] for t in d['trials']]==list(CASES)
    n=sum(t['frames'] for t in d['trials']);n0=sum(r['n'] for r in hist['trials'] if r['variant']=='original')
    items=[];skips=0;overview=[];zones=set()
    for t in d['trials']:
        p=ROOT/t['trial'];meta=read(p/'trial.json');rows=verify_archive(p,meta);zones.update(t['zones']);case=t['case'];a=t['audit'][NEW]
        assert len(rows)==t['frames'] and meta['simulated'] and not meta['control']
        dropped=int(rows[-1]['skipped_total'])-int(rows[0]['skipped_total']);skips+=dropped
        q=round(float(np.percentile([float(r['pair_ms']) for r in rows],95)),1)
        desc=a['screen'];recovered=a['restored_frames']
        if recovered:desc='第 '+str(recovered[0])+' 帧恢复'
        if case=='E07':desc=f"搜索 {a['active_s']:.2f} 秒，未接管"
        if case=='E06':desc='<b class="warn">未恢复</b>' if not recovered else desc
        play=p/'video/play.html';assert (p/'video/original.mp4').exists() and (p/'video/review.mp4').exists()
        items.append([link(play,case),CASES[case][0],len(rows),dropped,q,desc,str(a['post_lock'])+'/'+str(a['post_frames'])])
        overview.append([case,t['trial'],len(rows),dropped,q,*[t['audit'][k]['screen'] for k in TAGS]])
    assert zones=={'HOLD','CENTER','WEAK','STRONG'}
    with (OUT/'overview.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['case','source','frames','skip_delta','pair_p95_ms',*TAGS]);w.writerows(overview)
    sample=ROOT/d['trials'][7]['trial']/'video/review.mp4';v=cv.VideoCapture(str(sample));v.set(1,110);ok,img=v.read();v.release();assert ok and cv.imwrite(str(OUT/'example.jpg'),img)
    url=Path(os.path.relpath(sample,OUT)).as_posix()
    page=f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V15.12 工作台自检与回放</title>
<style>body{{font:16px/1.75 'Microsoft YaHei',sans-serif;color:#173244;background:#f2f6f8;max-width:1080px;margin:32px auto;padding:0 15px}}header,section{{background:white;padding:18px 24px;margin:16px 0;border-radius:12px;border:1px solid #d8e4ea}}h1,h2{{line-height:1.35}}h2{{font-size:21px}}a,b{{color:#006d63}}.warn{{color:#aa3e16}}aside{{background:#fff4e6;padding:12px;border-left:4px solid #d68738}}div{{overflow:auto}}table{{width:100%;font-size:15px;border-collapse:collapse}}td,th{{padding:7px 10px;text-align:left;border-bottom:1px solid #dce6eb}}th{{background:#142e42;color:white}}video{{width:100%;max-height:54vh;background:#0b1926}}small{{color:#4b6577}}</style>
<small>AURORA S　 /　{BUILD}　 /　PC 端软件集成检查　 /　2026-12-25</small>
<h1>三版追踪工作台：从选框到逐帧回放</h1>
<header><b>9 个模拟场景 · {n:,} 个已处理帧 · 18 个视频 · 每帧 {len(HEADER)} 列日志</b><p>三个算法的同帧输入、时间戳、非耗时字段及录像帧数已回读核对。仅模拟与历史回放；没有连接相机或输出电机指令。采集自检通过不代表算法验收通过。</p><aside>模拟 E06 前移未恢复。旧实物 D03 录像能恢复，仍需新实物样本。原项目 STEP-03 的 failed_gate 60% 不变。</aside></header>
<section><h2>01　模拟演练 · 点击编号可逐帧查看</h2><video src="{url}" controls muted preload="metadata" poster="example.jpg"></video><p>E08 合成目标缓慢往返，触发 CENTER、WEAK 和 STRONG；遮挡场景另触发 HOLD。仅为分级判断，不是云台运动。</p>"""
    page+=table(['回放','条件','存档帧','跳过帧','处理 P95 / ms','V15.11 观察结果','确认后锁定'],items)
    page+=f"""<p>前期双会话并发压力下，E06～E09 触发 STREAM_GAP，均保留为 REVIEW。表中为后续单会话逐项重跑。三版顺序计算，P95 只计处理函数，不含采集、显示或导出；共跳过 {skips} 个输入帧，不补帧。视频按处理帧的平均速率播放，真实时间以 ts.i64 为准。</p>
<p>另有 {gui['trials'][0]['frames']} 帧界面演练，覆盖鼠标拖框、撤销、二次确认、缺列阻断、深度异常阻断、中止和断流。模拟和实物目录分离。区域变化提示不作为身份标签。</p></section>
<section><h2>02　历史 Aurora S 原始数据复算</h2><p>6 段原始采集共 {n0:,} 帧，另加 2 种选框变化，不增加独立样本数。表格显示首次恢复帧，未恢复/无初始化单列。负样本用 15 秒搜索；D09 人工确认后有效窗口不足，不能据此宣布同距离拒绝通过。</p>"""
    tab=[]
    for r in hist['trials']:
        def result(k):
            a=r['results'][k];return '无法初始化' if a['end']=='UNAVAILABLE' else ('第 %d 帧'%a['first'] if a['first'] else '未接管' if r['extended'] else '未恢复')
        tab.append([r['scene'],dict(original='原框',R='右移 2 像素',small='每边内缩 2 像素')[r['variant']],r['n'],*[result(k) for k in TAGS]])
    page+=table(['旧录像','选框','帧数',*TAGS],tab)
    page+='<p>V15.10 与 V15.11 的首次恢复、确认后锁定及距离候选帧数已对照原离线汇总。旧算法无法建模时明确记录，不能当作安全拒绝。</p></section><section><h2>03　前移尺度专项检查</h2><p>固定 38 像素合成纹理，14 Hz 时间戳，遮挡 42 帧，随后观察 84 帧。数据为锁定帧数，不是独立硬件实测。</p>'
    page+=table(['目标放大倍数','宽度 / px','模拟光轴深度 / cm',*TAGS],[[round(a['scale'],3),a['size'],round(a['z_cm'],2),*[a['counts'][k] for k in TAGS]] for a in scales['probes']])
    page+='<p>1.30 倍已出现失败，而模板上限为 1.30 倍；不能只归因于超出上限或视频跳帧。暂不放宽恢复门槛。</p></section><section><h2>04　记录</h2>'
    page+='　'.join(link(OUT/f,title) for f,title in [('overview.csv','汇总表'),('sessions.json','模拟结果'),('gui.json','界面自检'),('history.json','历史回归'),('scales.json','尺度复测')])+'</section></html>'
    for x in re.findall(r'(?:href|src|poster)="([^"]+)"',page):assert (OUT/x).is_file(),x
    (OUT/'report.html').write_text(page,encoding='utf8');print('PASS',n,n0,skips,len(HEADER))
if __name__=='__main__':main()
