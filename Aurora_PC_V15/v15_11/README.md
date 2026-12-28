# V15.11 · PC 离线影子算法

在 Aurora_PC_V15 根目录按顺序运行，输出为 results/v15_11。无需 SDK 采集或重新摆放目标。

```powershell
.\run.ps1 -script v15_11/evaluate.py
.\run.ps1 -script v15_11/transfer.py
.\run.ps1 -script v15_11/challenge.py
.\run.ps1 -script v15_11/compare.py
.\run.ps1 -script v15_11/report.py
```

`foreground.Foreground` 继承 V15.10 的 `Continuity`。保持 select(ts_ns, gray, z_m, xyxy) 与 update(ts_ns, gray, z_m) 接口。录入的是像素右下角不含边界的矩形；深度须已对齐并按 V15.10 同样预处理。选择失败报 ValueError，应提示重选，不能跳过。`requested` 是手选框，`roi` 是实际追踪的前景，`selection` 保存前景占比、质量和处理策略。`diag` 增加分区投票及竞争峰信息。质量不是身份置信概率。选区变更意味着尺寸与控制中心可能改变，当前不供控制闭环使用。

`probe.py` 仅为研发期单锚点诊断。`evaluate.py` 对 32 段原框运行，最近五段另做 2/4 像素扰动。`transfer.py` 额外比较 15 段早期返回样本的 90 组 2 像素扰动。`challenge.py` 是用重复帧和合成替换做的定向测试，并非独立采集；两版本负样本都采用 15 秒搜索预算，正样本使用原时间策略。未修改原工作台、旧算法或录像。试验临时版本在 pilot/、interim/ 中，仅作回溯，不用于最终统计。
