"""V15.7 offline replay, ablation and evidence report for the eight real trials."""
from pathlib import Path
import csv, json, sys, time, html
import numpy as np
import cv2 as cv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v15_7.recovery import tracker
from v15_5_console import filter_depth

OUT = ROOT / 'results' / 'v15_7'
OUT.mkdir(parents=True, exist_ok=True)
SESSIONS = ['20261224_141452_030293_V156C_LIVE', '20261224_142456_490756_V156C_LIVE']
METHODS = ['B', 'C', 'V15.7-M', 'V15.7-D', 'V15.7']
LABELS = {
    'B': 'V15.6-B \u4e25\u683c\u95e8\u63a7\u57fa\u7ebf',
    'C': 'V15.6-C \u51b7\u5374\u8bc1\u636e\u57fa\u7ebf',
    'V15.7-M': 'V15.7 \u4ec5\u9c81\u68d2\u8fd0\u52a8\u5224\u65ad',
    'V15.7-D': 'V15.7 \u4ec5\u89c6\u89c9/\u6df1\u5ea6\u89e3\u8026',
    'V15.7': 'V15.7 \u7ec4\u5408\u65b9\u6848'
}

def read(p): return json.loads(Path(p).read_text('utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def write_csv(path, records):
    if not records: return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)

def trial_paths():
    paths=[]
    for s in SESSIONS: paths += list((ROOT/'runs'/s).glob('C*/trial.json'))
    return sorted(paths, key=lambda p: read(p)['created'])

def load_trial(path):
    p=Path(path).parent; meta=read(path); lay=read(p/'layout.json')
    ts=np.fromfile(p/'ts.i64',dtype='<i8'); n=len(ts)
    im=np.memmap(p/'frames.bgr',mode='r',dtype='uint8').reshape((n,*lay['bgr_shape']))
    dep=np.memmap(p/'depth.f32',mode='r',dtype='<f4').reshape((n,*lay['depth_shape']))
    ref=np.load(p/'selection.npz')
    return meta, p, ts, im, dep, ref

def event_frame(meta, names):
    for e in meta.get('events', []):
        if e.get('event') in names and e.get('accepted', True): return int(e['frame'])
    return None

def replay(meta, ts, im, dep, ref, method):
    g0=cv.cvtColor(ref['bgr'],cv.COLOR_BGR2GRAY)
    tr=tracker(method); tr.select(int(ts[0])-66_666_667,g0,ref['z_m'],tuple(meta['roi']))
    out=[]; timings=[]
    for i,t in enumerate(ts):
        g=cv.cvtColor(im[i],cv.COLOR_BGR2GRAY); z=filter_depth(dep[i])
        a=time.perf_counter_ns(); e=tr.update(int(t),g,z); timings.append((time.perf_counter_ns()-a)/1e6)
        out.append(e)
    return out, timings

def consecutive(mask):
    best=cur=0
    for v in mask:
        cur=cur+1 if v else 0; best=max(best,cur)
    return best

def main():
    all_frames=[]; per=[]; reproduction=[]; timing=[]
    paths=trial_paths(); assert len(paths)==8, len(paths)
    for path in paths:
        meta,p,ts,im,dep,ref=load_trial(path); base_rows=rows(p/'frames.csv')
        for method in METHODS:
            es,ms=replay(meta,ts,im,dep,ref,method); timing.extend(ms)
            if method in ('B','C'):
                key=method+'_state'
                same=sum(str(e.state)==r[key] for e,r in zip(es,base_rows))
                reproduction.append(dict(trial=meta['trial_id'],method=method,n=len(es),same_state=same,different=len(es)-same))
            for i,(stamp,e) in enumerate(zip(ts,es),1):
                all_frames.append(dict(trial=meta['trial_id'],case=meta['case'],method=method,frame=i,ts_ns=int(stamp),state=e.state,reason=e.reason,box=str(e.box) if e.box else '',depth_m='' if e.depth_m is None else f'{e.depth_m:.6f}',votes=e.votes,depth_votes=e.depth_votes,confirmations=e.confirmations,budget_s=f'{e.budget_s:.3f}',score=f'{e.score:.5f}',runner_up='' if e.runner_up is None else f'{e.runner_up:.5f}'))
            visible=event_frame(meta, {'A_VISIBLE','B_VISIBLE','A_MOVED_VISIBLE'})
            arr=np.array([e.state=='LOCK' for e in es],bool)
            restored=np.array([str(e.reason).startswith('restored') for e in es],bool)
            post=arr[visible-1:] if visible else np.array([],bool)
            rix=np.where(restored & (np.arange(len(es)) >= (visible-1 if visible else 0)))[0]
            aix=np.where(restored)[0]
            first_restore=int(rix[0]+1) if len(rix) else None
            first_any_restore=int(aix[0]+1) if len(aix) else None
            first_loss=next((i+1 for i,e in enumerate(es) if e.state!='LOCK'),None)
            per.append(dict(trial=meta['trial_id'],case=meta['case'],created=meta['created'],method=method,frames=len(es),first_loss_frame=first_loss,first_restore_frame=first_restore,first_any_restore_frame=first_any_restore,first_budget_s=next((e.budget_s for e in es if e.state=='SEARCH'),None),final_state=es[-1].state,lock_frames=int(arr.sum()),lock_ratio_after_visible=round(float(post.mean()),4) if len(post) else None,restored_events=int(restored.sum()),visual_only_lock_frames=sum(e.reason in ('2d_only','restored_2d') for e in es),max_continuous_lock_after_restore=consecutive(arr[first_any_restore-1:] if first_any_restore else []),visible_event_frame=visible,post_visible_frames=len(post),no_takeover_after_visible=bool(not restored[visible-1:].any()) if visible else None))
    write_csv(OUT/'frames.csv',all_frames); write_csv(OUT/'per_trial.csv',per); write_csv(OUT/'baseline_reproduction.csv',reproduction)
    write_csv(OUT/'timing_rows.csv',[dict(ms=f'{x:.6f}') for x in timing])
    summary=[]
    for method in METHODS:
        q=[r for r in per if r['method']==method]
        pos=[r for r in q if r['case'] in ('C01','C02')]
        neg=[r for r in q if r['case'] in ('C04','C05')]
        summary.append(dict(method=method, label=LABELS[method], trials=len(q),
                             positive_final_lock=sum(r['final_state']=='LOCK' for r in pos),
                             positive_restore_events=sum(r['restored_events'] for r in pos),
                             negative_reacquisition=sum(r['restored_events'] for r in neg),
                             negative_no_takeover=sum(bool(r['no_takeover_after_visible']) for r in neg),
                             positive_mean_post_lock=round(float(np.mean([r['lock_ratio_after_visible'] for r in pos])),4),
                             mean_visual_only_frames=round(float(np.mean([r['visual_only_lock_frames'] for r in q])),4),
                             max_recovery_lock=max(r['max_continuous_lock_after_restore'] for r in q)))
    write_csv(OUT/'summary.csv',summary)
    html_text=['<!doctype html><meta charset="utf-8"><title>V15.7离线回放报告</title><style>body{font-family:Arial,"Microsoft YaHei";margin:32px}table{border-collapse:collapse;margin:12px 0}th,td{border:1px solid #aaa;padding:5px 8px}th{background:#eef}code{background:#f4f4f4;padding:2px 4px}</style>', '<h1>V15.7 鲁棒运动状态与持续身份保持：离线回放报告</h1>', '<p>数据：两轮 Aurora S 实验，C01→C02→C04→C05，共 2,425 帧、8 个 trial。仅回放已有录像，未连接设备。V15.6-B/C 源代码未修改。</p>', '<h2>1. 组合结果</h2>', '<table><tr><th>版本</th><th>正样本最终锁定</th><th>正样本恢复次数</th><th>负样本再次获取</th><th>负样本无接管</th><th>正样本可锁定比例</th><th>平均视觉-only帧</th></tr>']
    for r in summary: html_text.append('<tr>'+''.join(f'<td>{html.escape(str(r[k]))}</td>' for k in ['label','positive_final_lock','positive_restore_events','negative_reacquisition','negative_no_takeover','positive_mean_post_lock','mean_visual_only_frames'])+'</tr>')
    html_text += ['</table><h2>2. 解释边界</h2><ul><li>正样本指原目标返回场景，负样本指原目标移走或相似替换场景。</li><li>操作员确认帧是场景级时间标记，不是逐帧身份真值；恢复次数和锁定比例不能替代 IDF1 或真实身份准确率。</li><li>V15.7 的“视觉-only”表示暂不输出距离，不表示深度测量有效；可用于身份保持，但不能直接授权距离控制。</li><li>同外观、同位置、同深度的完全不可辨识替换仍是已知边界，不能宣称已解决。</li></ul>', '<h2>3. 产物</h2><p><code>summary.csv</code>、<code>per_trial.csv</code>、<code>frames.csv</code>、<code>baseline_reproduction.csv</code>、<code>timing_rows.csv</code>。</p>']
    (OUT/'report.html').write_text('\n'.join(html_text),encoding='utf-8')
    print(json.dumps({'trials':len(paths),'frames':len(all_frames),'summary':summary,'baseline':reproduction,'timing_p95_ms':float(np.percentile(timing,95))},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
