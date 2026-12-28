# V15.17 · 点选与粗框离线候选

双击项目根目录 `16_V15.17_离线单击选物.cmd`。默认 F04；点物体正面或拖框，软件在初选帧提取候选，随后用已归档帧预检并按顺序播放。空格暂停，重新点选回到选择帧；“原人工框”使用当时的鼠标坐标进入新版流程。F09 延长搜索和其他历史参数沿用录制协议。只使用原始对齐灰度和 Z，绝不接入设备或执行器；播放时间包含处理开销。原实物工作台是 V15.15，未接入新版。

`Smart.select(ts_ns, gray, z, request)` 接受 (x,y) 或右下不含的 (l,t,r,b)。深度单位米，输入 uint8 灰度。select 失败必须重选；`update` 按设备时间戳调用，PREVIEW 期间无盒、无距离，连续不稳定或时间间隔过大进入 RESELECT。默认 10 帧，最多 20 帧。旧 tracker 决定锁定后的身份与恢复，预检无权越过恢复门槛。二维跟踪不代表可用深度。`envelope` 只是按所选面的初始范围投影，不能直接用于控制。

## 从项目根目录复算
```powershell
.\run.ps1 -script v15_17/replay.py
.\run.ps1 -script v15_17/checks.py
.\run.ps1 -script v15_17/gui_check.py
.\run.ps1 -script v15_17/controls.py
.\run.ps1 -script v15_17/ablation.py
.\run.ps1 -script v15_17/supplement.py
.\run.ps1 -script v15_17/compare.py
.\run.ps1 -script v15_17/report.py
```

输出 `results/v15_17/report.html`。`results.csv` 一行一个请求，`run` 指向 `frames.csv` 和 `options.csv`，相同试次、相同 Surface、候选及精确框路径共享后续结果。输入无效时不借用同片其他框。预检拒绝按 INVALID 单列，不把无接管算成功。`box` 为原框，`click` 为中心点，`point_` 为中心周围模拟点，其他为粗框扰动。`action_n` 使用原始事件，F08、F09 操作窗为遮挡，不能视作运动。主要对照使用核验版本的 V15.16 main/stress，四段慢放重跑了对应旧版选框。pilot*.json 和 F_progress 是开发中间产物，不用于正式评价。

`controls` 使用 6 个旧失锁起点各自重复 12 帧构造输入，`same` 为正对照；`ablation` 使用可初始化的首个候选或初始质量最高候选，查看操作窗而非预检阶段。54 段包含开发样本，点选位置为模拟输入，不是盲测。V15.17 不替代身份核验或触边安全测试。
