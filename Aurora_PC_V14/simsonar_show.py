"""Render real V1.4 workbench screenshots for the supplied stereo recording.

This is a replay visualizer only. It does not create synthetic depth and does
not alter the V1.4 detector or tracker. Foreground boxes and pixel matches are
diagnostic overlays, explicitly labelled as non-YOLO auxiliary results.
"""
import json
import time
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

from PIL import ImageGrab

from fusion import Config, cv, np
import console
from simsonar_test import VIDEO, W, H, frames

HERE = Path(__file__).resolve().parent
OUT = HERE / "simsonar"
REPLAY = json.loads((OUT / "replay.json").read_text("utf-8"))
MATCHES = json.loads((OUT / "matches.json").read_text("utf-8"))


def frame_at(index):
    for i, ms, left, right in frames():
        if i == index:
            return ms, left, right
    raise IndexError(index)


def pick_points(points, limit=4):
    if not points:
        return []
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    chosen = [pts[0]]
    while len(chosen) < min(limit, len(pts)):
        candidate = max(
            (p for p in pts if p not in chosen),
            key=lambda p: min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in chosen),
        )
        chosen.append(candidate)
    return chosen


class ReplayApp(console.App):
    def start(self):
        self.s = None

    def tick(self):
        return None

    def close(self):
        self.root.destroy()

    def clear(self):
        return None

    def __init__(self, root):
        super().__init__(root, "SIMSONAR")
        root.title("V1.4 双目视频回放工作台 | 模型检测与辅助像素匹配分开显示")
        root.geometry("1640x900+40+30")
        root.minsize(1320, 760)
        body = self.c.master
        self.c.pack_forget()
        self.left_canvas = self.c
        self.right_canvas = tk.Canvas(body, bg="#03090e", highlightthickness=0)
        self.right_canvas.pack(side="right", fill="both", expand=True)
        self.left_canvas.pack(side="left", fill="both", expand=True)
        self.canvases = {"left": self.left_canvas, "right": self.right_canvas}
        self.photos = {}
        self.c = self.left_canvas
        self.conn.config(text="SIMSONAR  双目录像已加载", fg=console.GREEN)
        self.hint.config(text="蓝框=V1.4模型轨迹；紫色虚线=辅助运动候选；黄色编号=左右像素匹配点；不代表米制测距")
        self.note.config(text="离线回放  ·  未提供标定参数  ·  不输出米制距离  ·  仅用于观察双目对应关系")
        self.rate.config(text="输入 30.0 FPS  /  双目同步帧索引  /  V1.4 追踪结果按左右目独立计算")
        self.info.config(text="PC端回放  ·  不驱动云台  ·  不修改算法")
        for button in [self.roi, self.fish, self.enh, self.skip, self.cancel, self.retry, self.dots, self.flowbtn, self.adaptive, self.earlybtn, self.take]:
            button.config(state="disabled")
        for lab in self.bounds:
            for child in lab.master.winfo_children():
                if isinstance(child, tk.Button):
                    child.config(state="disabled")

    def _make_a(self, eye, bgr, d):
        model = d.get(eye + "_v14", {})
        return SimpleNamespace(
            raw=bgr,
            rgb=cv.cvtColor(bgr, cv.COLOR_BGR2RGB),
            cfg=Config(mode="fish", spatial=False),
            rows=model.get("rows", []),
            tid=model.get("tid"),
            box=model.get("box"),
            state=model.get("state", "IDLE"),
            zone=model.get("zone", "HOLD"),
            m={"valid": False, "reason": "无标定，未输出米制距离"},
        )

    def _overlay(self, eye, d, label):
        c = self.canvases[eye]
        x0, y0, ww, hh = self.rect
        def xy(x, y):
            return x0 + x * ww / W, y0 + y * hh / H
        box = d.get(eye)
        if box:
            u1, v1 = xy(box[0], box[1])
            u2, v2 = xy(box[2], box[3])
            c.create_rectangle(u1, v1, u2, v2, outline="#e153ff", width=3, dash=(10, 5), tags="diagnostic")
            c.create_text(u1 + 5, max(y0 + 18, v1 + 5), text="辅助运动候选（非YOLO）", anchor="nw", fill="#e153ff", font=(console.FONT, 10, "bold"), tags="diagnostic")
        for number, p in enumerate(pick_points(d.get("points", [])), 1):
            x, y = (p[0], p[1]) if eye == "left" else (p[2], p[3])
            u, v = xy(x, y)
            c.create_oval(u - 7, v - 7, u + 7, v + 7, fill="#ffe45c", outline="#111820", width=2, tags="diagnostic")
            c.create_text(u, v, text=str(number), fill="#111820", font=(console.FONT, 9, "bold"), tags="diagnostic")
        c.create_rectangle(x0 + 8, y0 + 8, x0 + 142, y0 + 36, fill="#0b1520", outline="", tags="diagnostic")
        c.create_text(x0 + 16, y0 + 22, text=label, anchor="w", fill="#ffffff", font=(console.FONT, 12, "bold"), tags="diagnostic")

    def render(self, index):
        ms, left, right = frame_at(index)
        d = REPLAY[index]
        m = MATCHES[index]
        for eye, bgr in [("right", right), ("left", left)]:
            self.c = self.canvases[eye]
            self.draw(self._make_a(eye, bgr, d))
            # console.App.draw stores only self.photo. Keep one PhotoImage
            # reference per canvas, otherwise the first (right) image can be
            # garbage-collected after the left image is drawn.
            self.photos[eye] = self.photo
            self._overlay(eye, m, "右画面" if eye == "right" else "左画面")
        self.c = self.left_canvas
        good = bool(m.get("good"))
        self.zone.config(text="HOLD   暂停", fg=console.MUTED)
        self.lock.config(text="鱼类模型轨迹：左 0 条 / 右 %d 条" % len(d.get("right_v14", {}).get("rows", [])))
        self.targets.config(text="帧 %d  ·  %.3f s  ·  V1.4 YOLOv8 + ByteTrack" % (index, float(ms) / 1000.0))
        self.valid.config(text="辅助左右匹配通过" if good else "辅助匹配不足", fg=console.GREEN if good else console.GOLD)
        self.range.config(text="水平像素差   " + ("%.1f px" % m["dx"] if m.get("dx") is not None else "—"))
        self.z.config(text="垂直像素差   " + ("%.1f px" % m["dy"] if m.get("dy") is not None else "—"))
        self.az.config(text="匹配点数量   %d" % len(m.get("points", [])))
        self.el.config(text="米制距离   未输出")
        self.point.config(text="像素视差仅作对应关系诊断；无内外参/基线")
        self.note.config(text="帧 %d / 224  ·  %.3f s  ·  左右图同帧回放  ·  紫框是辅助运动候选，不是检测框  ·  双目匹配 %s" % (index, float(ms) / 1000.0, "通过" if good else "不足"))
        self.root.update_idletasks()
        self.root.update()
        time.sleep(0.15)
        self.root.update()
        hwnd = self.root.winfo_id()
        image = ImageGrab.grab(window=hwnd)
        path = OUT / ("workbench_%03d.png" % index)
        image.save(path)
        return path


def main():
    root = tk.Tk()
    app = ReplayApp(root)
    wanted = [40, 65, 120, 147, 157]
    paths = [app.render(i) for i in wanted]
    app.close()
    print(json.dumps({"screenshots": [str(p) for p in paths]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
