# TubesPickAndPlace · 试管自动化工作站

A 臂负责在试管架之间抓放单支试管，B 臂负责在固定盒座和白桌之间搬运整盒。两个任务目前独立启动。仓库根目录放跨项目工具，具体的控制代码、配置和操作说明都在各自的子项目里。

## 从这里开始

| 要做什么 | 先读哪份文档 | 代码位置 |
| --- | --- | --- |
| A 臂 · 视觉伺服抓放、扫码和库存复核 | [单管分拣操作指南](projects/tube_sorting/START_HERE.md) | [visual_servo](projects/tube_sorting/visual_servo/) |
| A 臂 · Grid02 模型自检、更新 PPO 权重 | [更新权重](projects/tube_sorting/START_HERE.md#更新-ppo-权重) · [模型与工位参考](projects/tube_sorting/ppo/README.md) | [ppo](projects/tube_sorting/ppo/) |
| B 臂 · 盒座取盒、白桌放盒和取回 | [整盒搬运](projects/box_transfer/README.md) · [示范采集](projects/box_transfer/docs/demonstrations.md) | [tube_box_transfer](projects/box_transfer/src/tube_box_transfer/) |
| B 臂 · 训练和验证 ACT、Diffusion Policy | [训练说明](projects/box_transfer/training/README.md) | [training](projects/box_transfer/training/) |
| 手动拖动示教、双相机采集 | [PiPER-X 示教](projects/piperx_teach/README.md) | [piperx_teach](projects/piperx_teach/) |
| Quest 遥操作、三路 RGB 录像 | [遥操作说明](projects/teleop/README.md) | [teleop/src](projects/teleop/src/) |
| 按单次任务同步录制相机与机械臂反馈 | [真机录制说明](scripts/record_real.md) | [record_real.py](scripts/record_real.py) |

**Grid02 当前仅支持离线模型自检。** 原 A 臂同步录制已删除，缺少配准用的图像和位姿。更换权重不能恢复这些数据。详见[工位参考说明](projects/tube_sorting/ppo/README.md#为什么还需要工位参考)。

## 在已配置的工作站上离线检查

以下命令都从仓库根目录运行，可单独选择。两个 GUI 需要图形桌面。只想检查 PPO 时，直接运行第一条即可。

```bash
# 用固定样例验证 PPO 推理
./scripts/python.sh V4 -m ppo model

# 打开视觉伺服模拟界面或 PPO 离线界面
./projects/tube_sorting/scripts/run_visual_servo.sh
./projects/tube_sorting/scripts/run_ppo.sh

# 只查看 B 臂命令用法
./projects/box_transfer/box-arm --help
```

`V4` 是 [Python 启动脚本](scripts/python.sh) 的参数。脚本会切换到 `projects/tube_sorting/`，因此传给 Python 的相对路径从该目录解析。仓库根目录没有 `V4/` 文件夹。

上面的命令均不驱动机械臂。实机操作请先阅读对应子项目说明，核对设备归属、标定、路径净空与急停。同一台机械臂或相机一次只交给一个程序使用。

## 目录与数据

| 位置 | 用途 |
| --- | --- |
| [projects/tube_sorting/](projects/tube_sorting/) | 单管分拣的两套方法，项目内的 [common/](projects/tube_sorting/common/) 只服务于单管工位 |
| [projects/box_transfer/](projects/box_transfer/) | 整盒任务、点位、训练与验证，统一入口为 [box-arm](projects/box_transfer/box-arm) |
| [projects/piperx_teach/](projects/piperx_teach/) · [projects/teleop/](projects/teleop/) | 手动示教和 Quest 遥操作，分别维护运行环境 |
| [projects/common/](projects/common/) | 两个机械臂项目共用的几何、运动学、轨迹和日志模块 |
| [scripts/](scripts/) · [pyAgxArm/](pyAgxArm/) | 工作站启动与录制工具、机械臂 SDK |
| [code-edit](.agents/skills/code-edit/SKILL.md) · [repo-organize](.agents/skills/repo-organize/SKILL.md) | 本仓库的代码修改、目录归属、命名和清理规范 |

**从 GitHub 克隆后**，需另行准备 Python 环境和所用工位的本地资料。单管启动脚本使用根目录 `.venv/`。仓库包含 Grid02 当前权重和离线样例。TAPIR 检查点在本机 `projects/tube_sorting/models/`，B 臂训练数据和实验权重由 `projects/box_transfer/` 管理。

子项目的 `data/` 存放运行输入，`output/` 存放运行结果，Grid02 的结果单独写入 `ppo/runs/`。跨项目真机录制默认写入根目录 `datasets/real_station/`。部分历史输出仍是示教参考，清理前请核对读取方。文档中标为本地的路径可能只在原工作站上存在。
