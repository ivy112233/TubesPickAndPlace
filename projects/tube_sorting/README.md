# A 臂 · 单管分拣

[工作站首页](../../README.md) · [启动与更新权重](START_HERE.md) · [视觉伺服](visual_servo/README.md) · [Grid02 PPO](ppo/README.md) · [共用模块](common/README.md)

同一台 A 臂有两套抓放方法。先选方法，再按对应说明检查输入与运行条件。以下命令均在 `projects/tube_sorting/` 执行。

| 方法 | 启动界面 | 默认行为 | 主代码 |
| --- | --- | --- | --- |
| 视觉伺服 | `./scripts/run_visual_servo.sh` | 模拟双观察位抓放、扫码和库存流程 | [GUI](visual_servo/interface/cycle_gui.py) · [任务控制](visual_servo/interface/cycle_controller.py) · [抓放流程](visual_servo/workflow/observation2_cycle.py) |
| Grid02 直指版 PPO | `./scripts/run_ppo.sh` | 用固定样例检查策略推理 | [GUI](ppo/gui.py) · [部署入口](ppo/deploy.py) · [抓放流程](ppo/cycle.py) |

Grid02 默认离线。实机通过[固定标定与现场测量](ppo/README.md#固定标定与现场测量)定位，启动后会调爪并按需回观察位。使用前请阅读[实机流程](START_HERE.md#grid02-实机流程)。

## 修改代码或替换模型

| 目标 | 位置 |
| --- | --- |
| 改视觉伺服跟踪、抓取或放置 | [抓取对准](visual_servo/workflow/grasp_servo.py) · [放置对准](visual_servo/workflow/placement_servo.py) · [控制参数与反馈](visual_servo/workflow/servo_control.py) |
| 核对 PPO 的观测构造、推理和动作 | [输入](ppo/grid_input.py) · [策略](ppo/policy.py) · [运动](ppo/motion.py) |
| 更新同接口的 PPO 策略 | 按[权重更新步骤](START_HERE.md#更新-ppo-权重)替换 `ppo/weights/actor.pt`。安装器同步更新校验文件，项目只维护一份部署代码 |
| 核对相机、机械臂、标定或工位配置 | [common/](common/README.md) · [config/](config/) · [运行配置](config/run_profile.yaml) |
| 修改两个项目共用的几何与运动学 | [projects/common/](../common/README.md) |

源码直接按实际目录组织。视觉伺服使用 `tube_sorting.visual_servo`，单管共用模块使用 `tube_sorting.common`，跨项目库使用 `common`。启动脚本会配置导入路径。

## 按任务查阅

- **操作与复查**　[双观察位与扫码](docs/gui_episodes.md) · [两观察位抓放](docs/observation2_cycle.md) · [放置后按压](docs/side_press_setup.md)
- **标定与示教**　[手眼标定](docs/handeye_calibration.md) · [标定脚本](scripts/calibration/README.md) · [抓放对准示教](docs/grasp_teaching.md) · [插入纠偏采集](docs/insertion_teaching.md)
- **独立任务**　[单独抓取](docs/grasp_only.md) · [中央码抓取](docs/central_grasp.md) · [中央码自动插管](docs/central_auto.md)
- **算法与仿真**　[视觉伺服模块及数据流](docs/workflow_overview.md) · [EAIK 与 XY 伺服](docs/eaik_xy_servo.md) · [仿真场景参考](docs/simulation_scene_reference.md)
- **历史资料**　[视觉伺服参数、实验和回放记录](docs/visual_servo_reference.md) · [早期设计](docs/history/plan.md) · [实施记录](docs/history/implementation_status.md)

## 环境、数据和离线测试

启动脚本调用仓库根目录的 `.venv/bin/python`。Python 版本和基础依赖见 [pyproject.toml](pyproject.toml)。GUI 还需要 Tk 和图形会话，PPO 推理需要 PyTorch。视觉伺服默认为 LK 光流，选择 TAPIR 时需要本机的 `models/causal_bootstapir_checkpoint.pt`。

`data/` 存放标定、几何和示教输入。真机默认分为 `output/visual_servo/` 和 `output/ppo/`，离线结果见 `experiments/tests/` 和 `experiments/ppo/`。各类文件说明见[运行结果](../../README.md#运行结果)。部分任务会读取历史输出中的示教文件，清理前请核对配置和引用。完整录制、测试夹具和工作站环境仅保存在本地。

运行时会自动创建所需目录。若想提前建好单管目录，可在本目录执行 `python3 scripts/organize_outputs.py`。重复执行只补齐缺失目录，不移动旧文件或创建链接。

```bash
# 检查 GUI 入口、目录和权重安装逻辑
../../scripts/python.sh V4 -m pytest -q ppo/test_entrypoints.py ppo/test_weights.py

# 原工作站有本地 test/ 和回放资料时，可运行完整离线测试
../../scripts/python.sh V4 -m pytest -q test ppo
```

离线检查不验证实机轨迹。GUI 的实机开关、启动后的动作和中止方式见[操作指南](START_HERE.md)。
