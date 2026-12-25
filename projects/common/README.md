# 机器人公共模块

`tube_sorting` 和 `box_transfer` 共用以下四个模块。每个目录的 `__init__.py` 导出公共接口，调用方可以直接从对应模块导入。

| 模块 | 职责 | 实现 |
| --- | --- | --- |
| [kinematics](kinematics/) | PiPER X 正逆运动学、关节分支选择和 MoveJ 路径检查 | [eaik.py](kinematics/eaik.py) |
| [geometry](geometry/) | 坐标变换、姿态转换、位姿距离和向量校验 | [pose.py](geometry/pose.py) |
| [trajectory](trajectory/) | 直线 MoveJ 规划、路点跟踪和速度曲线 | [linear_movej.py](trajectory/linear_movej.py)、[motion_profile.py](trajectory/motion_profile.py) |
| [diagnostics](diagnostics/) | 结构化错误和终端日志 | [errors.py](diagnostics/errors.py)、[terminal_logging.py](diagnostics/terminal_logging.py) |

## 两个 common 目录如何区分

本目录的导入名为 `common`，由 [A 臂单管分拣](../tube_sorting/README.md) 和 [B 臂整盒搬运](../box_transfer/README.md) 共用。[单管分拣内部的 common](../tube_sorting/common/README.md) 使用 `tube_sorting.common`，负责相机、标定和工位配置。修改共享算法时，请分别检查两个调用方。

## 使用方式

仓库内的启动脚本已配置导入路径。在仓库根目录自行运行 Python 时，将 `projects/` 加入搜索路径。

```bash
export PYTHONPATH="$PWD/projects${PYTHONPATH:+:$PYTHONPATH}"
```

```python
from common.kinematics import EaikIK
from common.geometry import from_pose
from common.trajectory import plan_line
from common.diagnostics import TaskError
```

安装到其他 Python 环境时，在仓库根目录执行 `python -m pip install -e 'projects/common[eaik]'`。发行包名保留为 `tube-robot-common`，Python 导入名为 `common`。构建 PiPER X 模型还需要能导入 [pyAgxArm](../../pyAgxArm/)。

## 项目分工

试管分拣的阶段名、实验数据、工位配置和垂直插放策略由 `tube_sorting` 管理。盒座的路径点、速度、CAN 和夹爪逻辑由 `box_transfer` 管理。
