# V15.10 离线候选

从 Aurora_PC_V15 根目录在 PowerShell 分别执行：

```powershell
.\run.ps1 -script v15_10/evaluate.py
.\run.ps1 -script v15_10/challenge.py
.\run.ps1 -script v15_10/roi_check.py
.\run.ps1 -script v15_10/compare.py
.\run.ps1 -script v15_10/report.py
```

结果位于 `results/v15_10/`。未改动 V15.9、录像及实物入口。仅限人工框选近似刚性表面。`continuity.Continuity()` 是测试候选，`extended=True` 是独立 15 秒观察支路。`events.Visibility` 只输出区域变化提示，不是身份或真实遮挡标签；`preflight` 需由上层提供同一选框对应的十帧深度。正式指标使用原始人工确认点。

历史录像沿用原版评估初始化与时间戳。近期五段逐帧对照原版关键输出，D09 含待复核，未按通过计。`decisions.csv` 保留近期全部和发生接续的旧片段，完整逐试次指标在 `trials.csv`。所有选框与人为干扰对照均非独立录制。未做云台、板端、浑浊水下或长时间连续验证。
