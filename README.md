# TubesPickAndPlace · 试管自动化工作站

A 臂负责在试管架之间抓放单支试管，B 臂负责在固定盒座和白桌之间搬运整盒。两个任务目前独立启动。仓库根目录放跨项目工具，具体的控制代码、配置和操作说明都在各自的子项目里。

## 从这里开始

| 要做什么 | 先读哪份文档 | 代码位置 |
| --- | --- | --- |
| A 臂 · 视觉伺服抓放、扫码和库存复核 | [单管分拣操作指南](projects/tube_sorting/START_HERE.md) | [visual_servo](projects/tube_sorting/visual_servo/) |
| A 臂 · Grid02 直指版 PPO 抓放、模型自检和更新权重 | [操作指南](projects/tube_sorting/START_HERE.md#grid02-实机流程) · [标定与控制](projects/tube_sorting/ppo/README.md) | [ppo](projects/tube_sorting/ppo/) |
| B 臂 · 盒座取盒、白桌放盒和取回 | [整盒搬运](projects/box_transfer/README.md) · [示范采集](projects/box_transfer/docs/demonstrations.md) | [tube_box_transfer](projects/box_transfer/src/tube_box_transfer/) |
| B 臂 · 训练和验证 ACT、Diffusion Policy | [训练说明](projects/box_transfer/training/README.md) | [training](projects/box_transfer/training/) |
| B 臂 · can1 拖动示教、三路 RGB 采集与 D455 动态遮罩 | [PiPER-X 三相机示教](projects/piperx_capture/README.md) | [piperx_capture](projects/piperx_capture/) |
| Quest 遥操作、三路 RGB 录像 | [遥操作说明](projects/teleop/README.md) | [teleop/src](projects/teleop/src/) |
| 按单次任务同步录制相机与机械臂反馈 | [真机录制说明](scripts/record_real.md) | [record_real.py](scripts/record_real.py) |

Grid02 实机使用固定标定、本次双相机观测和机械臂反馈。**实机窗口启动时会自动调爪，可能移动机械臂。** 使用前请阅读[工位与试管尺寸说明](projects/tube_sorting/ppo/README.md#固定标定与现场测量)。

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
| [projects/piperx_capture/](projects/piperx_capture/) · [projects/teleop/](projects/teleop/) | B 臂被动拖动示教和 Quest 遥操作 |
| [projects/common/](projects/common/) | 两个机械臂项目共用的几何、运动学、轨迹和日志模块 |
| [scripts/](scripts/) · [pyAgxArm/](pyAgxArm/) | 工作站启动与录制工具、机械臂 SDK |
| [code-edit](.agents/skills/code-edit/SKILL.md) · [repo-organize](.agents/skills/repo-organize/SKILL.md) | 本仓库的代码修改、目录归属、命名和清理规范 |

**从 GitHub 克隆后**，需另行准备 Python 环境和所用工位的本地资料。单管启动脚本使用根目录 `.venv/`。仓库包含 Grid02 当前权重和离线样例。TAPIR 检查点在本机 `projects/tube_sorting/models/`，B 臂训练数据和实验权重由 `projects/box_transfer/` 管理。

## 运行结果

在对应子项目下找 `output/`。每次真机验证单独建目录，按北京时间排序。例如，`projects/tube_sorting/output/ppo/20261225_143012_123456_AG4_BE4_single/` 表示一次从 A 架 G4 到 B 架 E4 的单管抓放。

| 子项目 | 任务 | 默认目录 |
| --- | --- | --- |
| `box_transfer` | 放盒到白桌 · `box-arm validate` | `output/place_on_table/` |
| `box_transfer` | 从白桌取盒 · `box-arm validate-pick` | `output/pick_from_table/` |
| `box_transfer` | 放回基座、完整流程（预留） | `output/place_in_fixture/`、`output/full_cycle/` |
| `tube_sorting` | Grid02 实机观测、空跑、抓取、抓放 | `output/ppo/` |
| `tube_sorting` | 视觉伺服 GUI 与单管抓放 | `output/visual_servo/` |

**复查一轮运行**　先打开 `result.json` 查看状态，再看 `console.log`、`events.jsonl` 和 `config_snapshot.json`。整盒验证保留原生 `outcome` 和保持反馈，PPO 的完整凭据见 `complete.json`，视觉伺服 GUI 的每次尝试见 `attempts/`。批量验证在批次目录中每轮分开保存。流程结束不代表已验证实物落座。

**离线和训练**　单管模型自检、轨迹检查及回放基准写入 `experiments/ppo/`，模拟与诊断写入 `experiments/tests/`。新训练和分析任务指定输出路径时优先使用各子项目的 `experiments/`。可复用输入放在 `data/`，专门采集的样本放在 `datasets/`。跨项目录制仍写入根目录 `datasets/real_station/`。显式指定的输出目录优先。

**历史数据**　原有 `ppo/runs/`、`output/runs/`、旧验证记录和训练权重均保留原位。部分文件仍用于示教、部署校验、回放或防重复执行。不要按目录名批量删除。运行结果默认只保存在本机，空目录在首次使用时创建。
