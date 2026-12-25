# 单管分拣共用模块

这里存放视觉伺服和 Grid02 共用的工位实现。跨项目的几何、轨迹、运动学基础库仍在 [projects/common](../../common/README.md)。为避免与该包重名，本目录不定义顶层 Python 包 `common`。

| 目录或文件 | 用途 | Python 导入路径 |
| --- | --- | --- |
| `hardware/` | 机械臂、CAN、相机和设备锁 | `wrist_tube_sorter.hardware` |
| `calibration/camera/` | 手眼标定、投影、坐标变换和像素参考 | `wrist_tube_sorter.calibration` |
| `vision/observation/` | 观察位、架体定位和库存识别 | `wrist_tube_sorter.observation` |
| `vision/grasp/` | 管口检测、跟踪和抓取感知 | `wrist_tube_sorter.grasp` |
| `kinematics/` | 机械臂模型、正逆解和关节计算 | `wrist_tube_sorter.transport` |
| `motion/` | 运动准备、插值、轨迹服务和诊断 | `wrist_tube_sorter.transport` |
| `workflow/` | 工位配置、示教参考、夹持与插放检查、参数校验 | `wrist_tube_sorter.workflow` |
| `inventory/`、`pressing/`、`recording/` | 库存、按压和运行证据 | 对应的 `wrist_tube_sorter` 子包 |
| `rack_canvas.py` | 两个 GUI 共用的孔位绘制和点击映射 | `wrist_tube_sorter.rack_canvas` |

## 维护约定

[原导入目录](../src/wrist_tube_sorter/) 用相对符号链接指向本目录和 [visual_servo](../visual_servo/README.md)。保留符号链接，避免维护两份源码。混合职责的 `workflow` 和 `transport` 按文件映射。新建模块时同步增加对应链接，并用 `ppo/test_entrypoints.py` 检查运行记录的源码清单是否覆盖它。

工位配置与参考数据仍由子项目的 `config/`、`data/` 等目录提供。部分示教参考仍由 `ppo/preflight.py` 从 `output/runs/` 读取。整理历史记录前请先核对依赖。
