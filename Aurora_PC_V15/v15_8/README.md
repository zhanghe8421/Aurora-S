# V15.8｜离线回归及三算法观测工作台（无运动控制）

新工作台见 [操作说明](工作台操作说明.md)。以下是原离线算法的回归流程。从 Aurora_PC_V15 目录使用现有工程环境运行：

```powershell
.\run.ps1 -script 'v15_8/inputs.py'
.\run.ps1 -script 'v15_8/evaluate.py'
.\run.ps1 -script 'v15_8/stress.py'
.\run.ps1 -script 'v15_8/report.py'
```

按顺序检查每步退出码。结果位于 `results/v15_8`。重复运行会重写该目录同名输出，不写入原录像或前版结果。`inputs.py` 的独立尺度抽查不参与跟踪，参考帧来自两批历史审计，不作身份真值。新采数据应独立评测，不能混入这 16 段开发集。

`from v15_8.spatial import tracker`，调用 `m=tracker()`、`m.select(ts_ns,gray,z_m,xyxy)`、`e=m.update(ts_ns,gray,z_m)`。输入是严格递增的设备时间戳、灰度图、经 filter_depth 处理的同帧 Z 深度和初始选框。算法只读取当前及过去输入，新工作台仅作观察与记录。`VERIFY` 为位移复核；`SEARCH`、`CONFIRM`、`VERIFY`、`RESELECT` 均不得输出目标框或测距。`LOCK` 时 depth_m 可能为空；D7 仅产生记录候选，不能授权动作。终态 `RESELECT` 须重新选择。恢复原因 `restored_shift` 应与 `restored` 一起计数。

状态：LOCK → SEARCH → CONFIRM（普通）或 VERIFY（位移）→ LOCK；冲突回 SEARCH，超时或大时间戳断裂进入 RESELECT。空间判断为尺度与光轴深度的几何复核，不是完整世界坐标预测。参数及实测边界见报告。`strict` 是 V15.8 关闭位移分支，其余 `no_*` 是单模块消融对照，不用于实物控制。

V15.8 仍会把与原目标观测一致的替换物当成原物，不能作为安全控制依据。独立入口 12_V15.8_实物三算法对照.cmd 会校验版本、记录列和存档。旧 V15.7 启动器不包含 V15.8。
