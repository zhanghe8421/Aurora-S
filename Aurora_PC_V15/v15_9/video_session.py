"""Attach video generation to one session. Files are published only after verification."""
import os,time,json,traceback
from pathlib import Path
from html import escape
from .video import ROOT,read,export

def write_text(path,text):
    tmp=path.with_suffix('.tmp');tmp.write_text(text,encoding='utf8');tmp.replace(path)

class SessionVideos:
    def __init__(self,folder):
        self.folder=Path(folder);self.finished={};self.last=None;self.tried=set()
        self.status='等待录像';self.publish()

    def publish(self):
        links=[]
        for trial,info in self.finished.items():
            name=escape(trial.name);state=escape(info['state']);n=info['raw']['frames']
            links.append(f'<p><a href="{name}/video/play.html">{name} · 查看回放</a>　{state} / {n} 帧　<a href="{name}/video/original.mp4">原画</a>　<a href="{name}/video/review.mp4">对照</a></p>')
        page='<!doctype html><meta charset=utf-8><title>实验录像</title><style>body{font:17px/2 Microsoft YaHei,sans-serif;background:#0d1e30;color:#e7f1ff;margin:5%}a{color:#6be2c6}p{border-bottom:1px solid #32556b;padding:10px}</style><h2>Aurora S　实验录像</h2>'+escape(self.folder.name)+'<br>每轮结束后生成。新录像请刷新本页。REVIEW 为待复核，非验收结论。<br>'+escape(self.status)+''.join(links)
        write_text(self.folder/'videos.html',page)
        write_text(self.folder/'video_status.json',json.dumps(dict(status=self.status,clips=len(links),updated=time.time()),ensure_ascii=False))

    def scan(self):
        for trial in sorted(self.folder.glob('D*/trial.json'),key=lambda p:p.parent.stat().st_ctime):
            p=trial.parent
            if p in self.tried:continue
            try:m=read(trial)
            except (OSError,ValueError):continue
            if m['state'] not in ('COMPLETE','REVIEW'):continue
            self.tried.add(p);self.status='正在生成 '+p.name;self.publish()
            try:
                dest=p/'video'
                if not dest.is_dir():export(p)
                info=read(dest/'video.json')
                if info['trial']!=p.name or any(not (dest/x).is_file() for x in ('original.mp4','review.mp4','play.html')):raise IOError('视频记录不完整')
                self.last=dest/'play.html';self.finished[p]=info;self.status='已生成 '+p.name
            except Exception:
                self.status='导出失败 '+p.name+'，请检查 video_error.txt'
                write_text(p/'video_error.txt',traceback.format_exc())
            self.publish()
