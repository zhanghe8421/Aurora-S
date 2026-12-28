# V15.13 · 离线候选

在 Aurora_PC_V15 根目录执行。不会打开相机、改动旧版或写入原始试次。新增完成的 V15.12 实物 E01 和 E08 在重新运行时纳入原框回归。中止和待复核项单列。

```powershell
.\run.ps1 -script v15_13/evaluate.py
.\run.ps1 -script v15_13/challenge.py
.\run.ps1 -script v15_13/compare.py
.\run.ps1 -script v15_13/report.py
```

`Texture` 沿用 `Foreground.select(ts_ns,gray,z,box)` 及 `update`。`selection['recovery_check']` 是独立复核能力标志，original 保留原判定，ready 为各尺度均能建区，limited 表示部分尺度不可用。原尺度不能建区时抛出 ValueError 提示重选。质量分数并非身份概率。新布局只在选择时计算并冻结；同一尺度已有固定分区时不绕过其否决。当前未接入实时工作台。

`results/v15_13/pilot` 是发现 E07 内缩误锁时的早期版本。最终统计以同级目录中最新输出为准。负样本采用 15 秒搜索与原有门槛。扰动保留原录像时间戳；同一录像的相同有效选框和策略复用计算，不算独立试次。报告中 E09 及 E07 为开发集而非盲测。
