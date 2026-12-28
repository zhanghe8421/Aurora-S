# Aurora-S

思岚 Aurora S 双目相机的 PC 端目标追踪与测距项目。面向水箱内静止和低速物体：选中目标后，结合灰度纹理与深度判断目标是否还在、是否允许恢复跟踪，并输出中心、弱跟随、强跟随或暂停状态。鱼群用于复杂场景压力测试。

- **实物工作台 V15.15**：在相同输入上比较 V15.13 与 V15.14，支持录像和逐帧记录。只观察，不控制云台或机器人。
- **离线候选 V15.17**：点选或粗框后先判断目标区域是否稳定，再交给 V15.16 跟踪。尚未替换实物工作台算法。
- [优化记录与数据口径](docs/优化记录.md) · [V15.17 接口与原实验步骤](Aurora_PC_V15/v15_17/README.md) · [历史回放结果](Aurora_PC_V15/results/v15_17/results.csv)

## 快速检查（不接相机）

在仓库根目录执行。建议 Windows x64、Python 3.12，安装 Python 时保留 Tcl/Tk。使用新终端，不要预设指向其他工程的 `CAM3576_ROOT`。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B tests/test_snapshot.py -v
.\.venv\Scripts\python.exe -B Aurora_PC_V15/v15_15_console.py --sim
```

自检使用合成灰度和深度，检查候选预检、无效深度拒绝、时间中断、历史文件校验与统计。`--sim` 为模拟界面，不需要真实目标。若需实物输入，先按厂商授权取得 Win64 SDK 2.2.0，将 `slamtec_aurora_remote_sdk.dll` 放入 `Aurora_PC_V13AB/`，连接设备后改用 `--live`。项目默认设备地址为 `192.168.11.1`。无需刷机。

## 目录与依赖

| 目录 | 内容 |
| --- | --- |
| `Aurora_PC_V15/` | 普通物体跟踪、三维恢复、历代工作台、回放及分析脚本 |
| `Aurora_PC_V13AB/`、`Aurora_PC_V13C/`、`Aurora_PC_V13D/`、`Aurora_PC_V14/` | SDK 接口、坐标计算、早期图像融合及跟踪基线 |
| `CAM3576_PC_V12/`、`sim/` | 共用图像流水线、模板跟踪及鱼群对照代码 |
| `udcp/` | V6 低分辨率残差图像增强网络定义，不含训练权重 |
| `Aurora_PC_V15/results/` | 选定的统计、算法输出和版本清单，不是完整采集目录 |

保留目录相对位置和原始换行符。历史 `.cmd`、`run.ps1` 是原实验室入口，依赖外部工程的 `.venv`、`tools/project_db.py` 和实验数据库，不是独立安装程序。在新环境请优先用上面的 Python 命令。早期说明中的设备、路径和测试数据仅对应当时环境。

`requirements.txt` 面向核心自检和模拟工作台。鱼群检测另需 Ultralytics、PyTorch、检测权重、追踪配置与数据集，可设置 `CAM3576_ROOT` 指向含 `sim/` 的完整原工程。增强另需 PyTorch 和 `udcp/runs/udcp_v6/last.pth`，也可以用 `UDCP_SOURCE` 指定增强工程。部分绘图与性能脚本另需 matplotlib、psutil。

仓库不含原始视频、灰度与深度采集、设备日志、模型权重、固件、厂商二进制文件或个人数据库。历史数据路径见 [sources.csv](Aurora_PC_V15/results/v15_17/sources.csv)，重跑离线演示和完整回归需要自行恢复对应 `Aurora_PC_V15/runs/` 归档。部分脚本会重写 `results/`，请在副本中复算。实物空气实验、离线回放、合成验证不等于水下标定或机器人闭环验收。
