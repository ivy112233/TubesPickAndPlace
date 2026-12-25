# 单管分拣共用模块

这里存放视觉伺服和 Grid02 共用的工位实现。跨项目的几何、轨迹、运动学基础库仍在 [projects/common](../../common/README.md)。为避免与该包重名，本目录不定义顶层 Python 包 `common`。

| 目录或文件 | 用途 | Python 导入路径 |
| --- | --- | --- |
| `hardware/` | 机械臂、CAN、相机和设备锁 | `tube_sorting.common.hardware` |
| `calibration/camera/` | 手眼标定、投影、坐标变换和像素参考 | `tube_sorting.common.calibration.camera` |
| `vision/observation/` | 观察位、架体定位和库存识别 | `tube_sorting.common.vision.observation` |
| `vision/grasp/` | 管口检测、跟踪和抓取感知 | `tube_sorting.common.vision.grasp` |
| `kinematics/` | 机械臂模型、正逆解和关节计算 | `tube_sorting.common.kinematics` |
| `motion/` | 运动准备、插值、轨迹服务和诊断 | `tube_sorting.common.motion` |
| `workflow/` | 工位配置、示教参考、夹持与插放检查、参数校验 | `tube_sorting.common.workflow` |
| `inventory/`、`pressing/`、`recording/` | 库存、按压和运行证据 | 对应的 `tube_sorting.common` 子包 |
| `rack_canvas.py` | 两个 GUI 共用的孔位绘制和点击映射 | `tube_sorting.common.rack_canvas` |

## 导入示例

从 `projects/tube_sorting/` 运行 `../../scripts/python.sh V4` 后，可分别导入单管工位配置和跨项目几何运算。

```python
from tube_sorting.common.workflow.config import Config
from common.geometry import from_pose
```

[标定记录读取器](calibration/camera/records.py) 会把旧记录中指向 `TubesPickAndPlace/V4/` 的绝对路径解析到当前项目，再按原哈希核对内容。无需创建同名文件夹或改写原始记录。

## 维护约定

按实际目录导入模块。新增代码直接放在本目录或 [visual_servo](../visual_servo/README.md) 下。运行 `ppo/test_entrypoints.py` 检查源码清单是否覆盖新增文件。

工位配置与参考数据仍由子项目的 `config/`、`data/` 等目录提供。部分示教参考仍由 `ppo/preflight.py` 从 `output/runs/` 读取。整理历史记录前请先核对依赖。
