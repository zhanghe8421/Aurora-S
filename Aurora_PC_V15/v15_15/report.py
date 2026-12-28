"""Collect completed same-version simulator runs and independent archive readbacks."""
from pathlib import Path
import sys,os,csv,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v15_15.protocol import ROOT,BUILD,CASES,NEW,TAGS,versions,save,verify_archive,summarize
from v15_15.videos import read,load,Overlay,cv
OUT=ROOT/'results/v15_15'

def main():
    ver=versions();hist=read(OUT/'history.json');fault=read(OUT/'interruptions.json')
    assert hist['hashes']==fault['hashes']==ver
    index={}
    for f in sorted(ROOT.glob('runs/*_V1515_SIM/gui_check.json')):
        if read(f.parent/'session.json')['versions']!=ver:continue
        for r in read(f)['results']:index[r['case']]=r
    assert set(index)==set(CASES)
    items=[];links=[];n=0;rows=[]
    for key in CASES:
        rec=index[key];p=ROOT/rec['path'];m,rr,frames,t,marks=load(p)
        assert m['state']=='COMPLETE' and m['simulated'] and not m['control'] and m['case']==key
        assert rr==verify_archive(p,m) and summarize(rr,m)==rec['audit']==m['audit']
        mv=read(p/'video/video.json');assert mv['raw']['frames']==mv['review']['frames']==len(rr)==rec['frames']
        assert mv['raw']['codec']==mv['review']['codec']=='H264'
        n+=len(rr);a,b=[m['audit'][k] for k in TAGS];url=Path(os.path.relpath(p/'video',OUT)).as_posix()
        if key=='F05':
            ix=next(i for i,r in enumerate(rr) if int(r[NEW+'_witness']) and r[TAGS[0]+'_state']!='LOCK')
            pic=Overlay(m,frames.shape[1:],len(rr),marks).draw(frames[ix],rr[ix],t[ix]);assert cv.imwrite(str(OUT/'demo.png'),pic)
        info=f'<a href="{url}/play.html">同步回放</a>'
        msg='原物恢复' if key=='F08' and b['restored_frames'] else '未再接管' if key=='F09' and not b['risk'] else b['screen']
        items.append(f"<tr><td>{key}　{CASES[key][0]}</td><td>{len(rr)}</td><td>{a['action_lock']}/{a['action_n']}</td><td>{b['action_lock']}/{b['action_n']}</td><td>{b['action_assists']}</td><td>{msg}</td><td>{info}</td></tr>")
        rows.append(dict(case=key,simulated=True,trial=m['trial_id'],frames=len(rr),action_n=b['action_n'],old_lock=a['action_lock'],new_lock=b['action_lock'],new_candidate=b['action_candidate'],assist=b['action_assists'],zones=b['action_zones'],result=msg,path=rec['path']))
        if key=='F11':zones=b['action_zones']
    with (OUT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    assert len(hist['data'])==10 and sum(r['n'] for r in hist['data'])==3237
    for p in fault['paths']:assert read(ROOT/p/'trial.json')['state']=='REVIEW'
    html=f"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>V15.15 工作台自检与录像</title>
<style>body{{font:16px/1.75 'Microsoft YaHei',sans-serif;max-width:1080px;margin:32px auto;padding:0 4%;color:#16374d;background:#f4f8fa}}h1,h2{{line-height:1.4}}h2{{margin-top:1.8em}}b,a,small{{color:#006d60}}a{{margin-right:12px}}div{{overflow:auto}}table{{white-space:nowrap;border-collapse:collapse;width:100%;background:white;font-size:14px}}th,td{{padding:7px 9px;text-align:left;border-bottom:1px solid #dbe6ea}}th{{background:#15394d;color:white}}aside{{background:#e1f3ed;padding:16px;border-left:5px solid #188879}}img{{width:100%}}</style>
<small>AURORA S　/　{BUILD}　/　PC 模拟输入 · 不连接设备 · 无控制输出</small>
<h1>双算法工作台：录制、对照与回放自检</h1><aside>12 个场景完成录制，共 {n:,} 帧。24 个 H.264 文件全部解码，索引、事件帧和时间戳对应。中止与断流各 1 次，另行标为 REVIEW。自检通过仅表示链路可用，不等于跟踪全部成功。</aside>
<h2>01　操作窗口内的锁定帧数</h2><div><table><tr><th>项目</th><th>全片帧数</th><th>V15.13</th><th>V15.14</th><th>接续帧</th><th>新版表现</th><th>录像</th></tr>{''.join(items)}</table></div>
<p>F08、F09 操作窗为遮挡阶段，此时暂停才是预期行为。其余按提示连续操作；框选和结束后的静止时间不计入分母。F11 中心稳定 {zones['CENTER']} 帧、弱跟随 {zones['WEAK']} 帧、强跟随 {zones['STRONG']} 帧。F12 只是模拟相对位移，不能证明运动补偿有效。</p>
<h2>02　F05 模拟图：扩大选框后，备用前景参与接续</h2><img src="demo.png" alt="F05 模拟画面与双版本对照"><p>使用合成纹理与深度，非 Aurora S 实拍。F02、F06、F07 在前后移动、偏框、转动时均出现外观匹配失败，最终提示重选。这三组没有建立备用区域。冻结原算法，不以降低身份门槛换取满分。</p>
<h2>03　历史实拍回放核对</h2><p>已将 E 系列 10 段旧实拍（3,237 帧）送入新工作台的双算法处理模块。逐帧比对状态、原因、框、深度、距离候选、警戒等级、票数和确认帧数，与 V15.14 离线报告两版记录一致。E08 第一次出现 34 帧备用接续，最长连续跨度 1.93 秒。此处没有重新采集实物。</p>
<p><a href="summary.csv">模拟统计表</a><a href="history.json">实拍回放核查</a><a href="interruptions.json">异常测试</a><a href="../v15_14/report.html">上轮算法报告</a></p>
<h2>04　实物第一项</h2><p>打开实物对照入口。40 厘米，带字纸盒正面朝向镜头。选择 F01 并拖框，等待两版连续 10 帧空间锁定和深度通过后按空格。保持不动，30 秒内不遮挡。按提示依次点蓝色标记、黄色确认，等待 6 秒和导出完成。只有 F08、F09 需要遮挡。</p></html>"""
    for href in re.findall('(?:href|src)="([^"]+)"',html):assert (OUT/href).is_file(),href
    (OUT/'report.html').write_text(html,encoding='utf8');print('PASS',len(rows),n,'frames, ',2*len(rows),'movies')
if __name__=='__main__':main()
