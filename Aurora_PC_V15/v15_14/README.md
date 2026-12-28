# V15.14 前景接续 · PC 离线候选

仅使用已归档数据，不启动 SDK、工作台或执行器。旧版 V15.13 和 V15.12 在线算法不变。

在 Aurora_PC_V15 下按顺序执行（输出到 results/v15_14，不要并行覆盖）：

```powershell
.\run.ps1 -script v15_14/evaluate.py
.\run.ps1 -script v15_14/checks.py
.\run.ps1 -script v15_14/report.py
```

`Ensemble.select(ts_ns, gray, z, box)` 接收选择帧、对齐的米制轴向深度和左上右下边界；`update(ts_ns, gray, z)` 沿用 Texture 的返回结构。diag.witness 标记本帧备用接续，diag.refusal 标记否决原因。备用区和初选模板只来自选择帧，搜索期间不允许接续。非锁定时不输出框或深度。距离候选由外部 D7 负责，不能用 LOCK 代替距离有效性。

原片范围冻结在 results/v15_12/supplement_134514/sources.csv。main/frames 是 42 条原框配对回放；stress 含 6 段×12 组偏差以及两次 E08 互换坐标，各含两版；ablation 比较不细分尺度或固定最大合格区。action_n 仅用于 E01/E08 静止或运动评估，遮挡案例按确认窗、首次失锁后和恢复后观察。controls 的构造画面不是独立实物试次，使用同一帧重复 15 次，D7 在插入点重置。pilot 目录是发现双候选恢复缺陷的旧试验，最终结果以根目录为准。

局限：仅对保留外围的有界前景启用，低纹理、多个连通目标、快速转动和水下环境尚未验证。备用接续依赖当前帧证据，未对连续接续时长设置硬上限。不能依据本报告直接接入电机。下一轮应采集独立实物横移、手持粗框、交叉替换和长时漂移样本，并确认独立标志点误差与实际深度误差。
