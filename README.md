# 试管自动化工作站

| 子项目 | 用途 |
| --- | --- |
| [tube_sorting](projects/tube_sorting/) | Piper 单管抓取、分拣与插放（V4） |
| [box_transfer](projects/box_transfer/) | 第二台机械臂的整盒搬运与模型训练 |
| [teleop](projects/teleop/) | Quest 遥操 Piper X 与三路 RGB 录像（ROS 2 Humble） |
| [common](projects/common/) | 共用的运动学、位姿运算、轨迹规划和诊断模块 |

用 [单次真机录制脚本](scripts/record_real.md) 分别采集 A 单管抓放和 B 盒座到白桌的三路 RGB、机械臂反馈和时间对齐表。

单管分拣的视觉伺服与 PPO 启动、模型自检和权重更新见 [tube_sorting 操作指南](projects/tube_sorting/START_HERE.md)。工作站入口见 [START_HERE.txt](START_HERE.txt)。

单管分拣的代码和配置统一放在 `projects/tube_sorting/`。`scripts/python.sh V4` 中的 `V4` 是环境选择参数。
